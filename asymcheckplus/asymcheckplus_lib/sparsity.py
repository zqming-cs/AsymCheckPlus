from collections import defaultdict, deque
from math import isfinite

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


# Find one byte of the global cutoff at a time using the ordering of positive FP32 values.
def _cutoff_bits(pipe, chunks):
    prefix = 0
    for shift in (24, 16, 8, 0):
        histogram = torch.zeros(256, dtype=torch.int64)
        for values in chunks.values():
            for delta in values:
                bits = delta.view(torch.int32)
                digits = bits >> shift
                if shift < 24:
                    digits = digits[(digits >> 8) == (prefix >> (shift + 8))]
                histogram += torch.bincount((digits & 255).to(torch.int64), minlength=256)
        pipe.send(histogram.tolist())
        prefix = pipe.recv()
    return float(torch.tensor(prefix, dtype=torch.int32).view(torch.float32))


def _profile_process(pipe, shared):
    torch.set_num_threads(1)
    try:
        while True:
            command = pipe.recv()
            if command is None:
                return
            total, density, cutoff, cross_rank = command
            k = max(1, int(total * density))
            candidates = torch.empty(0)
            chunks = defaultdict(list)
            counts = defaultdict(lambda: [0, 0])
            while (item := pipe.recv()) is not None:
                index, size = item
                delta = shared[:size].abs()
                delta.nan_to_num_(nan=float("inf"), posinf=float("inf"), neginf=float("inf"))
                if cutoff is None:
                    chunks[index].append(delta)
                    if not cross_rank:
                        top = torch.topk(delta, min(k, size), sorted=False).values
                        candidates = torch.cat((candidates, top))
                        if candidates.numel() > k:
                            candidates = torch.topk(candidates, k, sorted=False).values
                else:
                    counts[index][0] += int((delta < cutoff).sum())
                    counts[index][1] += size
                pipe.send(True)
            if cutoff is None:
                if cross_rank:
                    cutoff = _cutoff_bits(pipe, chunks)
                else:
                    cutoff = float(candidates.min()) if candidates.numel() else 0.0
                if not isfinite(cutoff):
                    cutoff = 0.0
                for index, values in chunks.items():
                    counts[index] = [sum(int((d < cutoff).sum()) for d in values), sum(d.numel() for d in values)]
            pipe.send((cutoff, dict(counts)))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


class SparsityProfiler:
    # Reuse one shared buffer instead of passing the full checkpoint through IPC.
    def __init__(self, density, group=None):
        self.density = density
        self.group = group
        self.shared = torch.empty(1 << 20, dtype=torch.float32).share_memory_()
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.worker = context.Process(target=_profile_process, args=(child, self.shared), daemon=True)
        self.worker.start()
        child.close()

    def _read(self):
        while not self.pipe.poll(0.5):
            if not self.worker.is_alive():
                raise RuntimeError(f"Sparsity profiler exited with status {self.worker.exitcode}")
        return self.pipe.recv()

    def begin(self, total, cutoff):
        self.cross_rank = self.group is not None and cutoff is None
        self.total = total
        self.pipe.send((total, self.density, cutoff, self.cross_rank))

    def add(self, partition, current, previous):
        for start in range(0, current.numel(), self.shared.numel()):
            size = min(self.shared.numel(), current.numel() - start)
            torch.sub(current.narrow(0, start, size).float(),
                      previous.narrow(0, start, size).float(), out=self.shared[:size])
            self.pipe.send((partition, size))
            self._read()

    def finish(self):
        self.pipe.send(None)
        if self.cross_rank:
            total = torch.tensor(self.total, dtype=torch.int64)
            dist.all_reduce(total, group=self.group)
            self._select_global_cutoff(int(total))
        return self._read()

    def _select_global_cutoff(self, total):
        k = max(1, int(total * self.density))
        prefix = 0
        for shift in (24, 16, 8, 0):
            histogram = torch.tensor(self._read(), dtype=torch.int64)
            dist.all_reduce(histogram, group=self.group)
            for digit, count in reversed(list(enumerate(histogram.tolist()))):
                if k <= count:
                    prefix |= digit << shift
                    break
                k -= count
            self.pipe.send(prefix)

    def close(self):
        self.pipe.close()
        self.worker.join(2)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join()
        self.worker.close()


class SnapshotFrequency:
    def __init__(self, observations, group=None):
        self.group = group
        self.history = deque(maxlen=observations)
        self.interval = 1
        self.low = set()
        self.stable_high = set()
        self.refresh = None
        self.fsr = {}

    def full_sample(self, step):
        return self.refresh is None or step >= self.refresh

    def observe(self, step, full, sampled):
        if self.refresh is None:
            self.history.append(full)
            if len(self.history) < self.history.maxlen:
                return
            initial = self.history[0]
            counts = [len(initial & later) for later in self.history]
            if self.group is not None:
                tally = torch.tensor(counts, dtype=torch.int64)
                dist.all_reduce(tally, group=self.group)
                counts = tally.tolist()
            if not counts[0]:
                return
            self.fsr = {i: count / counts[0] for i, count in enumerate(counts) if i}
            for interval, retention in self.fsr.items():
                if retention < 1:
                    break
                self.interval = interval
            if self.interval > 1:
                self.low = set.intersection(*list(self.history)[-self.interval:])
                self.stable_high = sampled - self.low
                self.refresh = step + self.interval
            return
        self.stable_high.intersection_update(full)
        if step >= self.refresh:
            self.low = (self.low | self.stable_high) & full
            self.stable_high = sampled - self.low
            self.refresh = step + self.interval
