from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryFile
import time

import torch


MIB = 1 << 20
COMPRESS_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
MAX_BATCH_BYTES = 64 * MIB


# Sync the directory entry after publishing a file or directory.
def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


# Expose a CPU tensor as bytes without copying a contiguous input.
def raw_bytes(tensor):
    return memoryview(tensor.reshape(-1).contiguous().view(torch.uint8).numpy())


# Select differences by magnitude and return their signed values.
def signed_topk(current, previous, ratio):
    delta = current.float() - previous.float()
    k = max(1, int(delta.numel() * ratio))
    indices = torch.topk(delta.abs(), k, sorted=False).indices
    return indices.to(torch.int32), delta[indices]


# Count the bytes used by the indices and values of a sparse chunk.
def retained_bytes(elements, ratio):
    return 8 * max(1, int(elements * ratio))


@dataclass(frozen=True)
class Costs:
    compress_start: float
    compress_per_byte: float
    write_start: float
    write_per_byte: float

    # Compress only when the saved write time covers compression.
    def select(self, dense, encoded):
        compression = self.compress_start + self.compress_per_byte * dense
        return encoded < dense and compression < self.write_per_byte * (dense - encoded)

    # Estimate the batch size from compression and write costs.
    def batch_bytes(self, total_encoded, chunks, dense_per_chunk):
        if not total_encoded or not chunks:
            return MIB
        chunk_bytes = total_encoded / chunks
        chunk_seconds = self.compress_start + self.compress_per_byte * dense_per_chunk
        # Use the paper's batch size formula and cap the size of the write buffer.
        optimum = math.sqrt(total_encoded * self.write_start * chunk_bytes / max(chunk_seconds, 1e-9))
        return max(1, min(total_encoded, MAX_BATCH_BYTES, round(max(chunk_bytes, optimum))))


# Fit a startup cost and a cost per byte from timing samples.
def _fit_cost(sizes, durations):
    average_x, average_y = sum(sizes) / len(sizes), sum(durations) / len(durations)
    slope = sum((x - average_x) * (y - average_y) for x, y in zip(sizes, durations))
    slope /= sum((x - average_x) ** 2 for x in sizes)
    slope = max(1e-12, slope)
    return max(1e-9, average_y - slope * average_x), slope


# Measure compression and disk write times on a few buffer sizes.
def profile_costs(directory, ratio):
    sizes = (64 * 1024, 512 * 1024, 4 * MIB)
    compression, writes = [], []
    for size in sizes:
        now = torch.linspace(-1, 1, size // 4)
        old = now * 0.95
        c_times, w_times = [], []
        data = raw_bytes(now)
        for _ in range(3):
            start = time.perf_counter()
            signed_topk(now, old, ratio)
            c_times.append(time.perf_counter() - start)
            with TemporaryFile(dir=directory) as file:
                start = time.perf_counter()
                file.write(data)
                file.flush()
                os.fdatasync(file.fileno())
                w_times.append(time.perf_counter() - start)
        compression.append(median(c_times))
        writes.append(median(w_times))
    return Costs(*_fit_cost(sizes, compression), *_fit_cost(sizes, writes))


class WriteBatch:
    # Keep track of the pieces waiting for the next batch.
    def __init__(self, writer, size):
        self.writer = writer
        self.size = size
        self.pieces = []
        self.used = self.offset = 0

    # Split an incoming tensor across batches when needed.
    def add(self, tensor):
        data = tensor.reshape(-1).contiguous().view(torch.uint8)
        self.offset += data.numel()
        start = 0
        while start < data.numel():
            count = min(self.size - self.used, data.numel() - start)
            self.pieces.append(data.narrow(0, start, count))
            self.used += count
            start += count
            if self.used == self.size:
                self.flush()

    # Hand the current batch to the writer and reset it.
    def flush(self):
        if self.used:
            self.writer.write(self.pieces, self.used)
            self.pieces.clear()
            self.used = 0


# Split a partition into chunks without flattening its tensors.
def chunk_pieces(pieces, workers, capacity=None):
    # Use the same boundaries as torch.chunk on the flattened partition.
    elements = sum(count for _, _, count in pieces)
    chunk_size = min(torch.iinfo(torch.int32).max, math.ceil(elements / workers))
    if capacity is not None:
        chunk_size = min(chunk_size, capacity)
    chunk, remaining = [], chunk_size
    for index, offset, count in pieces:
        while count:
            width = min(remaining, count)
            chunk.append((index, offset, width))
            offset += width
            count -= width
            remaining -= width
            if not remaining:
                yield chunk
                chunk, remaining = [], chunk_size
    if chunk:
        yield chunk


# Find the directory for a single rank in a checkpoint.
def rank_directory(root, tag, rank):
    return root / tag / f"rank-{rank:05d}"


# Verify and restore the full checkpoint and its committed deltas.
def read_checkpoint(root, tag, rank):
    chain, visited = [], set()
    while tag is not None:
        if Path(tag).name != tag or not tag.startswith("step-") or tag in visited:
            raise ValueError(f"Invalid checkpoint parent {tag}")
        if not (root / tag / "COMMITTED").is_file():
            raise RuntimeError(f"Checkpoint {tag} is not committed")
        visited.add(tag)
        directory = rank_directory(root, tag, rank)
        metadata = torch.load(directory / "metadata.pt", map_location="cpu", weights_only=True)
        chain.append((directory, metadata))
        tag = metadata["parent"]

    specs = chain[-1][1]["specs"]
    tensors = [torch.empty(count, dtype=getattr(torch, dtype)) for dtype, count in specs]
    # Load the full checkpoint first, then apply its deltas in order.
    for directory, metadata in reversed(chain):
        if metadata["specs"] != specs:
            raise ValueError("Checkpoint changed tensor layout within the delta chain")
        offsets = [0] * len(specs)
        digest = hashlib.sha256()
        with (directory / "data.bin").open("rb") as stream:
            for index, offset, count, k in metadata["records"]:
                if offsets[index] != offset or offset + count > tensors[index].numel():
                    raise ValueError("Checkpoint records do not cover tensor data in order")
                if k < 0:
                    if k != -1 or metadata["parent"] is None:
                        raise ValueError("Invalid empty differential in checkpoint")
                    offsets[index] += count
                    continue
                part = tensors[index].narrow(0, offset, count)
                byte_count = k * 8 if k else count * part.element_size()
                raw = bytearray(stream.read(byte_count))
                if len(raw) != byte_count:
                    raise IOError(f"Truncated checkpoint data in {directory}")
                digest.update(raw)
                if k:
                    if metadata["parent"] is None or k > count:
                        raise ValueError("Invalid sparse record in checkpoint")
                    indices = torch.frombuffer(raw, dtype=torch.int32, count=k).long()
                    values = torch.frombuffer(raw, dtype=torch.float32, count=k, offset=k * 4)
                    part.scatter_(0, indices, (part[indices].float() + values).to(part.dtype))
                else:
                    part.copy_(torch.frombuffer(raw, dtype=part.dtype, count=count))
                offsets[index] += count
            if stream.read(1) or digest.hexdigest() != metadata["sha256"]:
                raise IOError(f"Checkpoint checksum mismatch in {directory}")
        if offsets != [count for _, count in specs]:
            raise IOError(f"Checkpoint does not contain the full tensor layout in {directory}")
    return chain[0][1], tensors, len(chain)
