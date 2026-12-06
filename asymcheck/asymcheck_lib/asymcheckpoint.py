from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Queue
import json
import os
import time
import uuid

import torch
import torch.distributed as dist

from .checkpoint_compression import CheckpointCompressor
from .checkpoint_state import capture_state, check_supported_engine, restore_rng, restore_state
from .checkpoint_storage import (
    COMPRESS_DTYPES, MAX_BATCH_BYTES, WriteBatch, chunk_pieces, profile_costs, rank_directory,
    read_checkpoint, retained_bytes, sync_dir,
)
from .checkpoint_writer import CheckpointWriter
from .idle_profile import IdleProfiler, allocate_partitions, measure_d2h


@dataclass(frozen=True)
class Partition:
    phase: str
    fetch_hook: int
    pieces: list
    chunks: list
    compress: bool
    dense_bytes: int
    encoded_bytes: int
    budget_us: float | None
    skip: bool = False


class AsymCheckpoint:
    # Set up profiling, snapshots, and checkpoint recovery.
    def __init__(self, engine, directory, *, interval=1, warmup=10, workers=32,
                 ratio=0.01, anchor_every=8, compression_min_bytes=None, resume=False,
                 profile_only=False, write_batch_bytes=None, trace_snapshot=False):
        check_supported_engine(engine)
        if (interval < 1 or warmup < 1 or workers < 1 or anchor_every < 1 or not 0 < ratio <= 1
                or (compression_min_bytes is not None and compression_min_bytes < 0)):
            raise ValueError("Invalid checkpoint interval, warmup, workers, density, or threshold")
        if profile_only and resume:
            raise ValueError("Profiling without checkpoints cannot resume a checkpoint")
        self.engine = engine
        self.device = engine.device
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.interval, self.warmup, self.workers = interval, warmup, workers
        self.ratio, self.anchor_every = ratio, anchor_every
        self.compression_min_bytes = compression_min_bytes
        self.profile_only = profile_only
        if write_batch_bytes is not None and not 0 < write_batch_bytes <= MAX_BATCH_BYTES:
            raise ValueError("Checkpoint write batches must be between 1 byte and 64 MiB")
        self.write_batch_bytes = write_batch_bytes
        self.d2h = None
        self.trace_snapshot = trace_snapshot
        self.snapshot_profiler = None
        self.snapshot_trace = None
        identifier = [uuid.uuid4().hex[:12] if self.rank == 0 else None]
        dist.broadcast_object_list(identifier, src=0)
        self.identifier = identifier[0]
        self.profiler = IdleProfiler(self.device,
                                     self.directory / f"profile-{self.identifier}-rank{self.rank}.json")
        self.costs = None if profile_only else profile_costs(self.directory, ratio)
        self.stream = torch.cuda.Stream(device=self.device)
        self.flusher = None
        self.packager = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asymcheck-pack")
        self.compressor = None
        self.progress, self.cursor, self.rng = 0, 0, None
        self.restored = None
        self.previous, self.parent, self.depth = None, None, 0
        self.frame, self.specs = None, None
        self.partitions, self.pending = [], None
        self.copy_event = self.ready = None
        self.next_partition = 0
        self.phase_name = None
        self.fetch_index = -1
        self.results, self.known = [], []
        coordinator = engine.optimizer.parameter_offload.get_param_coordinator()
        self.fetch_stream = getattr(coordinator, "_PartitionedParameterCoordinator__allgather_stream", None)
        self.attach_hook_adapter = getattr(engine.optimizer, "attach_checkpoint", None)
        if self.attach_hook_adapter is not None:
            self.attach_hook_adapter(self)
        else:
            self.coordinator = coordinator
            self.original_fetch = self.coordinator.fetch_sub_module
            self.coordinator.fetch_sub_module = self._fetch_sub_module
        if resume:
            self._restore()

    # Mark a checkpoint complete after all ranks have finished writing.
    def _publish(self):
        if self.rank != 0:
            return
        waiting = []
        for tag in self.known:
            marker = self.directory / tag / "COMMITTED"
            if not all((rank_directory(self.directory, tag, rank) / "metadata.pt").is_file()
                       for rank in range(self.world)):
                waiting.append(tag)
                continue
            # Recovery can use this checkpoint once every rank has published its files.
            with marker.with_suffix(".tmp").open("w") as file:
                json.dump({"world_size": self.world, "tag": tag}, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(marker.with_suffix(".tmp"), marker)
            sync_dir(marker.parent)
            sync_dir(marker.parent.parent)
        self.known = waiting

    # Load the latest complete checkpoint and restore the training position.
    def _restore(self):
        start = time.perf_counter()
        tags = sorted(marker.parent.name for marker in self.directory.glob("step-*/COMMITTED"))
        if not tags:
            raise FileNotFoundError(f"No committed checkpoint in {self.directory}")
        tag = tags[-1]
        marker = json.loads((self.directory / tag / "COMMITTED").read_text())
        if marker["world_size"] != self.world or marker["tag"] != tag:
            raise ValueError("Checkpoint world size or tag does not match the current run")
        metadata, state, depth = read_checkpoint(self.directory, tag, self.rank)
        self.cursor, self.rng = restore_state(self.engine, metadata["tree"], state)
        if self.engine.global_steps != metadata["step"]:
            raise RuntimeError("Checkpoint optimizer step differs from its manifest")
        # The original dense values cannot be recovered from a lossy delta.
        self.parent, self.depth = tag, depth
        self.restored = {"step": self.engine.global_steps, "cursor": self.cursor, "tag": tag,
                         "chain_depth": depth, "seconds": time.perf_counter() - start, "verified": True}

    # Restore random state on the first replayed step and start profiling.
    def begin_iteration(self):
        if self.rng is not None:
            restore_rng(self.rng, self.device)
            self.rng = None
        if self.progress < self.warmup:
            self.profiler.start()

    # Track the forward or backward pass separately.
    def phase(self, phase):
        return _TrainingPhase(self, phase)

    # Observe parameter fetches when the optimizer has no hook adapter.
    def _fetch_sub_module(self, current_submodule, forward):
        phase = "forward" if forward else "backward"
        with self.observe_fetch(phase, current_submodule.ds_id):
            return self.original_fetch(current_submodule, forward)

    # Schedule the copies assigned to this parameter fetch.
    @contextmanager
    def observe_fetch(self, phase, module_id):
        if phase != self.phase_name:
            yield
            return
        self.fetch_index += 1
        with self.profiler.fetch(phase, self.fetch_index, module_id):
            yield
        while self.next_partition < len(self.partitions):
            partition = self.partitions[self.next_partition]
            if partition.phase != phase or partition.fetch_hook > self.fetch_index:
                break
            self._copy_partition("fetch")

    # Copy any partitions left over at the end of the pass.
    def _end_phase(self, phase):
        while self.next_partition < len(self.partitions) and self.partitions[self.next_partition].phase == phase:
            self._copy_partition("phase_tail")

    # Copy one partition to pinned memory on the snapshot stream.
    def _copy_partition(self, scheduled_at):
        partition = self.partitions[self.next_partition]
        if partition.skip:
            self.queue.put((partition, None, None, "skipped"))
            self.next_partition += 1
            return
        began = torch.cuda.Event(enable_timing=True)
        copied = torch.cuda.Event(enable_timing=True)
        training_stream = torch.cuda.current_stream(self.device)
        marker = f"AsymCheck/Snapshot/{scheduled_at}/{partition.phase}/{self.next_partition}"
        annotation = torch.profiler.record_function(marker) if self.snapshot_profiler else nullcontext()
        with annotation, torch.cuda.stream(self.stream):
            self.stream.wait_event(self.ready)
            self.stream.wait_stream(training_stream)
            if scheduled_at == "fetch" and self.fetch_stream is not None:
                self.stream.wait_stream(self.fetch_stream)
            began.record(self.stream)
            for index, offset, count in partition.pieces:
                source = self.source[index].narrow(0, offset, count)
                dest = self.frame[index].narrow(0, offset, count)
                dest.copy_(source, non_blocking=source.is_cuda)
            copied.record(self.stream)
        self.copy_event = copied
        self.queue.put((partition, began, copied, scheduled_at))
        self.next_partition += 1

    # Finish reading GPU state before the optimizer can change it.
    def before_update(self):
        # Finish copying the parameters and Adam moments before the next update.
        while self.next_partition < len(self.partitions):
            self._copy_partition("optimizer_boundary")
        if self.copy_event is not None:
            self.copy_event.synchronize()
            self.copy_event = None
        self._finish_snapshot_trace()
        if self.pending is not None and self.pending.done():
            self._wait_writer()
        self._publish()

    # Save the optional trace after the snapshot stream has finished.
    def _finish_snapshot_trace(self):
        if self.snapshot_profiler is not None:
            profiler, self.snapshot_profiler = self.snapshot_profiler, None
            profiler.__exit__(None, None, None)
            profiler.export_chrome_trace(str(self.snapshot_trace))

    # Finish profiling or schedule the next checkpoint when it is due.
    def after_update(self, cursor, *, anchor=False):
        self.progress += 1
        if self.progress == self.warmup:
            self.profiler.finish(self.warmup, self.engine.gradient_accumulation_steps())
        if (self.profile_only or self.profiler.report is None
                or (self.engine.global_steps % self.interval and not anchor)):
            return
        # Wait for the writer before reusing the pinned snapshot buffers.
        self._wait_writer()
        self._publish()
        self._request(cursor, anchor)

    # Collect the completed write before reusing the snapshot buffers.
    def _wait_writer(self):
        if self.pending is not None:
            self.results.append(self.pending.result())
            self.pending = None

    # Plan this snapshot and start its CPU packaging job.
    def _request(self, cursor, anchor):
        request_time = time.perf_counter()
        state = capture_state(self.engine, cursor)
        if self.specs != state.specs:
            self.frame = [torch.empty_like(tensor, device="cpu", pin_memory=True) for tensor in state.tensors]
            self.specs = state.specs
        anchor = anchor or self.previous is None or self.depth >= self.anchor_every or self.ratio == 1.0
        if self.previous is not None and (len(self.previous) != len(self.frame) or any(
            a.dtype != b.dtype or a.numel() != b.numel() for a, b in zip(self.previous, self.frame)
        )):
            anchor = True
        anchor = self._coordinate_anchor(anchor)
        partitions = []
        shared = os.statvfs("/dev/shm")
        local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
        # Reserve at most half the available space across the local ranks.
        headroom = shared.f_bavail * shared.f_frsize // (2 * max(1, local_ranks))
        if headroom < 16 * 1024:
            raise RuntimeError("AsymCheck needs free space in /dev/shm for checkpoint staging")
        snapshot_bytes = sum(tensor.numel() * tensor.element_size() for tensor in self.frame)
        capacity = (self.compressor.capacity if self.compressor is not None else
                    min(MAX_BATCH_BYTES // 4, headroom // 16, sum(tensor.numel() for tensor in self.frame)))
        if self.d2h is None:
            self.d2h = measure_d2h(self.device, self.stream)
        for phase, hook, pieces, budget in self._plan_partitions(state.tensors):
            chunks = list(chunk_pieces(pieces, self.workers, capacity)) if not anchor else []
            dense = sum(count * self.frame[index].element_size() for index, _, count in pieces)
            encoded = sum(self._encoded_size(chunk) for chunk in chunks)
            saves_time = self.costs.select(dense, encoded)
            if self.compression_min_bytes is not None:
                saves_time = dense >= self.compression_min_bytes and encoded < dense
            compress = not anchor and saves_time
            partitions.append(Partition(phase, hook, pieces, chunks, compress, dense, encoded, budget))
        partitions = self._choose_snapshots(partitions, anchor)
        compressed = [part for part in partitions if part.compress and not part.skip]
        if compressed and self.compressor is None:
            self.compressor = CheckpointCompressor(capacity, self.workers, self.ratio)
        estimated = sum(part.encoded_bytes for part in compressed)
        compressed_chunks = sum(len(part.chunks) for part in compressed)
        dense_compressed = sum(part.dense_bytes for part in compressed)
        tag = f"step-{self.engine.global_steps:09d}-{self.identifier}"
        self.known.append(tag)
        self.partitions, self.source = partitions, state.tensors
        self.next_partition = 0
        self.ready = torch.cuda.Event()
        # Start copying after the optimizer finishes updating the tensors.
        self.ready.record(torch.cuda.current_stream(self.device))
        self.queue = Queue()
        modeled_batch = self.costs.batch_bytes(estimated, compressed_chunks, dense_compressed / max(1, compressed_chunks))
        batch = self.write_batch_bytes or modeled_batch
        if self.flusher is None:
            self.flusher = CheckpointWriter(min(MAX_BATCH_BYTES, headroom // 4, snapshot_bytes))
        batch = min(batch, self.flusher.buffers.shape[1])
        if self.trace_snapshot and self.snapshot_trace is None:
            self.snapshot_trace = self.directory / f"snapshot-{tag}-rank{self.rank}.json"
            self.snapshot_profiler = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
            ])
            self.snapshot_profiler.__enter__()
        parent = self.parent if any(part.compress or part.skip for part in partitions) else None
        self.pending = self.packager.submit(
            self._persist, tag, self.engine.global_steps, parent, state.tree, self.queue,
            partitions, anchor, batch, modeled_batch, request_time,
        )

    def _coordinate_anchor(self, anchor):
        return anchor

    def _plan_partitions(self, tensors):
        return allocate_partitions(tensors, self.profiler.report, self.d2h)

    def _choose_snapshots(self, partitions, anchor):
        return partitions

    def _start_sparsity_profile(self, partitions, anchor, step):
        pass

    def _observe_partition(self, index, partition):
        pass

    def _finish_sparsity_profile(self, step):
        return {}

    # Estimate the bytes needed for retained values and dense slices.
    def _encoded_size(self, chunk):
        eligible, dense_bytes = 0, 0
        for index, _, count in chunk:
            tensor = self.frame[index]
            if tensor.dtype in COMPRESS_DTYPES:
                eligible += count
            else:
                dense_bytes += count * tensor.element_size()
        return dense_bytes + (retained_bytes(eligible, self.ratio) if eligible else 0)

    # Package ready partitions into batches for the writer process.
    def _persist(self, tag, step, parent, tree, queue, scheduled, anchor, batch, modeled_batch, request_time):
        torch.cuda.set_device(self.device)
        destination = rank_directory(self.directory, tag, self.rank)
        records, partitions = [], []
        compressed_chunks = 0
        self._start_sparsity_profile(scheduled, anchor, step)
        if self.previous is None or len(self.previous) != len(self.frame) or any(
            a.dtype != b.dtype or a.numel() != b.numel() for a, b in zip(self.previous, self.frame)
        ):
            self.previous = [torch.empty_like(tensor, pin_memory=False) for tensor in self.frame]
        self.flusher.begin(destination, {"step": step, "tree": tree, "parent": parent, "specs": self.specs})
        writer = WriteBatch(self.flusher, batch)
        for index in range(len(scheduled)):
            item = queue.get()
            if item is None:
                self.flusher.abort()
                return None
            partition, began, copied, scheduled_at = item
            before = writer.offset
            if copied is not None:
                # Wait for this partition's copy before reading its CPU buffer.
                copied.synchronize()
                self._observe_partition(index, partition)
            if partition.skip:
                records.extend((i, offset, count, -1) for i, offset, count in partition.pieces)
            elif partition.compress:
                for chunk, sparse in self.compressor.encode(partition.chunks, self.frame, self.previous):
                    compressed_chunks += any(indices is not None for indices, _ in sparse)
                    for piece, (indices, values) in zip(chunk, sparse, strict=True):
                        self._write_piece(writer, records, piece, indices, values)
            else:
                for piece in partition.pieces:
                    self._write_piece(writer, records, piece, None, None)
            partitions.append({"phase": partition.phase, "snapshot_bytes": 0 if partition.skip else partition.dense_bytes,
                               "partition_bytes": partition.dense_bytes, "skipped": partition.skip,
                               "fetch_hook": partition.fetch_hook, "scheduled_at": scheduled_at,
                               "d2h_milliseconds": began.elapsed_time(copied) if copied is not None else 0.0,
                               "planned_copy_us": partition.budget_us,
                               "selected_for_compression": partition.compress,
                               "compression_chunks": len(partition.chunks) if partition.compress else 0,
                               "payload_bytes": writer.offset - before})
        writer.flush()
        written = self.flusher.finish(records)
        frequency = self._finish_sparsity_profile(step)
        self.parent = tag
        self.depth = self.depth + 1 if parent is not None else 1
        return {"step": step, "tag": tag, "parent": parent, "parts": partitions, "batch_bytes": batch,
                "modeled_batch_bytes": modeled_batch,
                "compressed_chunks": compressed_chunks,
                "compressor_pid": self.compressor.process.pid if compressed_chunks else None,
                "seconds": time.perf_counter() - request_time, **written, **frequency}

    # Add one tensor slice to the batch and remember its layout.
    def _write_piece(self, writer, records, piece, indices, values):
        index, offset, count = piece
        current = self.frame[index].narrow(0, offset, count)
        if indices is None:
            writer.add(current)
            k = 0
        elif indices.numel():
            writer.add(indices)
            writer.add(values)
            k = indices.numel()
        else:
            k = -1  # This piece has no retained values in the chunk.
        # Subtract the previous dense snapshot when this piece is saved again.
        self.previous[index].narrow(0, offset, count).copy_(current)
        records.append((index, offset, count, k))

    # Drain or cancel pending work before closing the writer.
    def close(self, *, failed=False):
        if self.attach_hook_adapter is not None:
            self.attach_hook_adapter(None)
        else:
            self.coordinator.fetch_sub_module = self.original_fetch
        try:
            if failed:
                self._finish_snapshot_trace()
                if self.pending is not None:
                    self.queue.put(None)
                if self.profiler.profiler is not None:
                    self.profiler.profiler.__exit__(None, None, None)
            else:
                self.before_update()
                self._wait_writer()
                dist.barrier()
                self._publish()
                dist.barrier()
        finally:
            self.packager.shutdown(wait=True)
            if self.compressor is not None:
                self.compressor.close()
            if self.flusher is not None:
                self.flusher.close()
        if failed and self.pending is not None and self.pending.exception() is None:
            result = self.pending.result()
            if result is not None:
                self.results.append(result)
        return {"profile": self.profiler.report, "costs": None if self.costs is None else asdict(self.costs),
                "snapshot_trace": str(self.snapshot_trace) if self.snapshot_trace else None,
                "checkpoints": self.results, "restored": self.restored}


class _TrainingPhase:
    # Keep the profiling context for this pass.
    def __init__(self, checkpoint, name):
        self.checkpoint, self.name = checkpoint, name
        self.profiling = checkpoint.profiler.phase(name)

    # Reset the fetch count at the start of the pass.
    def __enter__(self):
        self.checkpoint.phase_name = self.name
        self.checkpoint.fetch_index = -1
        self.profiling.__enter__()

    # Close the trace section and finish pending copies for the pass.
    def __exit__(self, *exc):
        self.checkpoint.phase_name = None
        self.profiling.__exit__(*exc)
        if not exc[0]:
            self.checkpoint._end_phase(self.name)
