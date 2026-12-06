from concurrent.futures import ThreadPoolExecutor
from traceback import format_exc

import torch
import torch.multiprocessing as mp

from .checkpoint_storage import COMPRESS_DTYPES


def _compress_chunk(current, previous, pieces, ratio):
    delta = current - previous
    k = max(1, int(delta.numel() * ratio))
    indices = torch.topk(delta.abs(), k, sorted=False).indices.sort().values
    values = delta[indices]
    if not torch.isfinite(values).all():
        return [None] * len(pieces)

    ends = torch.tensor([count for count, _ in pieces]).cumsum(0)
    limits = torch.searchsorted(indices, ends).tolist()
    outputs, offset, first = [], 0, 0
    for (count, element_size), last in zip(pieces, limits, strict=True):
        if (last - first) * 8 < count * element_size:
            local = (indices[first:last] - offset).to(torch.int32)
            outputs.append((local.numpy().tobytes(), values[first:last].numpy().tobytes()))
        else:
            outputs.append(None)
        offset += count
        first = last
    return outputs


def _compression_process(pipe, buffers, workers, ratio):
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while (batch := pipe.recv()) is not None:
                jobs = [pool.submit(_compress_chunk, buffers[0, start:end], buffers[1, start:end], pieces, ratio)
                        for start, end, pieces in batch]
                pipe.send((True, [job.result() for job in jobs]))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send((False, format_exc()))
    finally:
        pipe.close()


class CheckpointCompressor:
    # Stage inputs in bounded shared memory and do subtraction and Top-k in the worker.
    def __init__(self, capacity, workers, ratio):
        self.capacity = capacity
        self.workers = workers
        self.buffers = torch.empty((2, capacity), dtype=torch.float32).share_memory_()
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(
            target=_compression_process, args=(child, self.buffers, workers, ratio), daemon=True,
        )
        try:
            self.process.start()
        except BaseException:
            self.pipe.close()
            raise
        finally:
            child.close()

    def _exchange(self, pending, batch):
        self.pipe.send(batch)
        while not self.pipe.poll(0.5):
            if not self.process.is_alive():
                raise RuntimeError(f"Checkpoint compressor exited with status {self.process.exitcode}")
        ok, results = self.pipe.recv()
        if not ok:
            raise RuntimeError(f"Checkpoint compressor failed:\n{results}")
        for (chunk, positions), outputs in zip(pending, results, strict=True):
            encoded = [(None, None)] * len(chunk)
            for i, output in zip(positions, outputs, strict=True):
                if output is None:
                    continue
                offsets, values = output
                if offsets:
                    encoded[i] = (torch.frombuffer(bytearray(offsets), dtype=torch.int32),
                                  torch.frombuffer(bytearray(values), dtype=torch.float32))
                else:
                    encoded[i] = torch.empty(0, dtype=torch.int32), torch.empty(0, dtype=torch.float32)
            yield chunk, encoded

    def encode(self, chunks, frame, previous):
        batch, pending, used = [], [], 0
        for chunk in chunks:
            floating = [(i, tensor, start, count) for i, (tensor, start, count) in enumerate(chunk)
                        if frame[tensor].dtype in COMPRESS_DTYPES]
            if not floating:
                if batch:
                    yield from self._exchange(pending, batch)
                batch, pending, used = [], [], 0
                yield chunk, [(None, None)] * len(chunk)
                continue
            width = sum(count for _, _, _, count in floating)
            if width > self.capacity:
                raise ValueError("Compression chunk exceeds the shared buffer")
            if len(batch) == self.workers or used + width > self.capacity:
                yield from self._exchange(pending, batch)
                batch, pending, used = [], [], 0
            start = used
            pieces = []
            for _, index, offset, count in floating:
                self.buffers[0, used:used + count].copy_(frame[index].narrow(0, offset, count))
                self.buffers[1, used:used + count].copy_(previous[index].narrow(0, offset, count))
                pieces.append((count, frame[index].element_size()))
                used += count
            batch.append((start, used, pieces))
            pending.append((chunk, [position for position, _, _, _ in floating]))
        if batch:
            yield from self._exchange(pending, batch)

    def close(self):
        self.pipe.close()
        self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process.close()
