import hashlib
import os
from time import perf_counter
from pathlib import Path
from queue import Empty, Full
from tempfile import TemporaryDirectory
from traceback import format_exc

import torch
import torch.multiprocessing as mp

from .checkpoint_storage import raw_bytes, sync_dir


# Wait for a writer command while the training process is alive.
def _receive(commands):
    parent = mp.parent_process()
    while parent is None or parent.is_alive():
        try:
            return commands.get(timeout=0.5)
        except Empty:
            continue
    return None


# Write and sync one rank before making its files visible.
def _write_rank(commands, results, buffers, destination, metadata):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as directory:
        path = Path(directory)
        digest = hashlib.sha256()
        writes = data_bytes = 0
        write_seconds = 0.0
        with (path / "data.bin").open("wb", buffering=0) as file:
            while True:
                message = _receive(commands)
                if message is None:
                    return False
                operation, *args = message
                if operation == "abort":
                    break
                if operation == "finish":
                    records, = args
                    begin = perf_counter()
                    os.fdatasync(file.fileno())
                    write_seconds += perf_counter() - begin
                    break
                if operation != "write":
                    raise RuntimeError(f"Unexpected checkpoint writer command: {operation}")
                slot, size = args
                with raw_bytes(buffers[slot, :size]) as data:
                    digest.update(data)
                    offset = 0
                    begin = perf_counter()
                    while offset < size:
                        written = file.write(data[offset:])
                        if not written:
                            raise OSError("Short checkpoint write")
                        offset += written
                    write_seconds += perf_counter() - begin
                writes += 1
                data_bytes += size
                results.send(("free", slot))
        if operation == "abort":
            results.send(("aborted", None))
            return True
        metadata.update(records=records, sha256=digest.hexdigest())
        with (path / "metadata.pt").open("wb") as file:
            torch.save(metadata, file)
            file.flush()
            os.fsync(file.fileno())
        sync_dir(path)
        os.rename(path, destination)
        sync_dir(destination.parent)
        disk_bytes = data_bytes + (destination / "metadata.pt").stat().st_size
        results.send(("saved", {"writes": writes, "data_bytes": data_bytes, "disk_bytes": disk_bytes,
                                "writer_pid": os.getpid(), "write_seconds": write_seconds}))
    return True


# Handle checkpoint requests in a separate CPU process.
def _run_writer(commands, results, buffers):
    try:
        while (message := _receive(commands)) is not None:
            operation, destination, metadata = message
            if operation != "begin":
                raise RuntimeError(f"Unexpected checkpoint writer command: {operation}")
            if not _write_rank(commands, results, buffers, destination, metadata):
                break
    except Exception:
        try:
            results.send(("error", format_exc()))
        except (BrokenPipeError, OSError):
            pass
    finally:
        results.close()


class CheckpointWriter:
    # Start the writer process with two reusable shared buffers.
    def __init__(self, capacity):
        context = mp.get_context("spawn")
        self.buffers = torch.empty((2, capacity), dtype=torch.uint8).share_memory_()
        self.commands = context.Queue(maxsize=len(self.buffers))
        self.results, sender = context.Pipe(duplex=False)
        self.process = context.Process(
            target=_run_writer, args=(self.commands, sender, self.buffers), daemon=True,
        )
        try:
            self.process.start()
        except BaseException:
            self.results.close()
            self.commands.close()
            raise
        finally:
            sender.close()
        self.free = list(range(len(self.buffers)))
        self.failed = False

    # Send a command and check whether the writer is still running.
    def _send(self, message):
        while self.process.is_alive():
            try:
                self.commands.put(message, timeout=0.5)
                return
            except Full:
                if self.results.poll():
                    result = self._receive()
                    if result is not None:
                        raise RuntimeError(f"Unexpected checkpoint writer reply: {result[0]}")
        self._receive()
        raise RuntimeError("Checkpoint writer closed before accepting the batch")

    # Return a writer reply or put a released buffer back into use.
    def _receive(self):
        while True:
            if self.results.poll(0.5):
                try:
                    operation, data = self.results.recv()
                except EOFError:
                    break
                if operation == "error":
                    self.failed = True
                    raise RuntimeError(f"Checkpoint writer failed:\n{data}")
                if operation == "free":
                    self.free.append(data)
                    return None
                return operation, data
            if not self.process.is_alive():
                break
        self.failed = True
        raise RuntimeError(f"Checkpoint writer exited with status {self.process.exitcode}")

    # Tell the writer where to save the next rank checkpoint.
    def begin(self, destination, metadata):
        self._send(("begin", destination, metadata))

    # Combine pieces in a free shared buffer and pass it to the writer.
    def write(self, pieces, size):
        while not self.free:
            if self._receive() is not None:
                raise RuntimeError("Checkpoint writer closed before releasing a buffer")
        slot = self.free.pop()
        # The writer returns the slot after its last read.
        torch.cat(pieces, out=self.buffers[slot, :size])
        self._send(("write", slot, size))

    # Collect freed buffers until the expected reply arrives.
    def _wait_for(self, expected):
        while (result := self._receive()) is None:
            pass
        operation, data = result
        if operation != expected:
            raise RuntimeError(f"Expected {expected} from checkpoint writer, got {operation}")
        return data

    # Wait for both data and metadata to reach disk.
    def finish(self, records):
        self._send(("finish", records))
        return self._wait_for("saved")

    # Discard the unfinished rank checkpoint.
    def abort(self):
        self._send(("abort",))
        self._wait_for("aborted")

    # Stop the writer and release its queues and buffers.
    def close(self):
        try:
            if not self.failed and self.process.is_alive():
                self._send(None)
            self.process.join(5)
        finally:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
            self.commands.cancel_join_thread()
            self.commands.close()
            self.results.close()
            self.process.close()
