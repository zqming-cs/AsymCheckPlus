from dataclasses import replace

import torch
import torch.distributed as dist

from bandwith_profiling.bandwidth_profile import BandwidthProfile

from asymcheck_lib.asymcheckpoint import AsymCheckpoint
from asymcheck_lib.checkpoint_storage import COMPRESS_DTYPES
from asymcheck_lib.idle_profile import allocate_partitions
from .sparsity import SnapshotFrequency, SparsityProfiler


class AsymCheckPlusCheckpoint(AsymCheckpoint):
    # Use the original checkpoint pipeline with the two AsymCheck+ policies.
    def __init__(self, engine, directory, *, warmup=100, bandwidth_backend="auto",
                 bandwidth_period_ms=10, dcgm_host="auto",
                 snapshot_policy="mixed", sparsity_observations=65, **options):
        if snapshot_policy not in ("adaptive", "mixed") or sparsity_observations < 3:
            raise ValueError("Use adaptive or mixed snapshots with at least three sparsity observations")
        if snapshot_policy == "mixed" and options.get("interval", 1) != 1:
            raise ValueError("Mixed snapshots need an interval of one optimizer step")
        super().__init__(engine, directory, warmup=warmup, **options)
        self.mixed = snapshot_policy == "mixed" and self.ratio < 1
        self.observations = sparsity_observations
        self.sparsity_group = dist.new_group(backend="gloo") if self.mixed and not self.profile_only and self.world > 1 else None
        self.frequency = SnapshotFrequency(self.observations, self.sparsity_group)
        self.layout = None
        self.plan = None
        self.sparsity = None
        self.profiling_sparsity = False
        self.cutoff = None
        uuid = str(torch.cuda.get_device_properties(self.device).uuid).removeprefix("GPU-")
        self.profiler.bandwidth = BandwidthProfile(f"GPU-{uuid}", backend=bandwidth_backend,
                                                 period_ms=bandwidth_period_ms, dcgm_host=dcgm_host)

    # All ranks take full snapshots on the same steps so their differentials can share a cutoff.
    def _coordinate_anchor(self, anchor):
        changed = self.layout != self.specs
        if self.sparsity_group is not None:
            flags = torch.tensor([anchor, changed], dtype=torch.int32)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.sparsity_group)
            anchor, changed = map(bool, flags.tolist())
        self.layout_changed = changed
        if changed:
            self.frequency = SnapshotFrequency(self.observations, self.sparsity_group)
            self.cutoff = None
        return anchor or changed

    # Keep the layout stable so a partition has the same ID at every checkpoint.
    def _plan_partitions(self, tensors):
        if self.layout != self.specs:
            peak = self.profiler.bandwidth_report["peak_bytes_per_s"]
            self.plan = allocate_partitions(tensors, self.profiler.report, self.d2h, peak)
            self.layout = self.specs
        return self.plan

    def _choose_snapshots(self, partitions, anchor):
        if not self.mixed or anchor or self.frequency.full_sample(self.engine.global_steps):
            return partitions
        return [replace(part, skip=True, compress=False) if i in self.frequency.low else part
                for i, part in enumerate(partitions)]

    # Refresh the Top-1% cutoff when all partitions are present.
    def _start_sparsity_profile(self, partitions, anchor, step):
        self.profiling_sparsity = self.mixed and not self.layout_changed and self.previous is not None
        if not self.profiling_sparsity:
            return
        if self.sparsity is None:
            self.sparsity = SparsityProfiler(0.01, self.sparsity_group)
        full = anchor or self.frequency.full_sample(step)
        self.sampled = {i for i, part in enumerate(partitions) if not part.skip}
        self.eligible = {i for i, part in enumerate(partitions) if not part.skip
                         and all(self.frame[j].dtype in COMPRESS_DTYPES for j, _, _ in part.pieces)}
        items = sum(count for part in partitions if not part.skip for j, _, count in part.pieces
                    if self.frame[j].dtype in COMPRESS_DTYPES)
        self.sparsity.begin(items, None if full else self.cutoff)

    def _observe_partition(self, index, partition):
        if not self.profiling_sparsity:
            return
        for j, start, count in partition.pieces:
            if self.frame[j].dtype in COMPRESS_DTYPES:
                self.sparsity.add(index, self.frame[j].narrow(0, start, count),
                                  self.previous[j].narrow(0, start, count))

    def _finish_sparsity_profile(self, step):
        rho = {}
        if self.profiling_sparsity:
            self.cutoff, counts = self.sparsity.finish()
            full = {i for i, (below, total) in counts.items() if i in self.eligible and below == total}
            rho = {i: below / total for i, (below, total) in counts.items() if total}
            self.frequency.observe(step, full, self.sampled)
            self.profiling_sparsity = False
        return {"effective_interval": self.frequency.interval,
                "full_sparsity_retention": self.frequency.fsr,
                "low_frequency_partitions": sorted(self.frequency.low),
                "differential_sparsity": rho, "sparsity_threshold": self.cutoff}

    def close(self, *, failed=False):
        try:
            result = super().close(failed=failed)
            result["pcie_profile"] = self.profiler.bandwidth_report
            return result
        finally:
            if self.profiler.bandwidth is not None:
                sampler, self.profiler.bandwidth = self.profiler.bandwidth, None
                sampler.close()
            if self.sparsity is not None:
                self.sparsity.close()
            if self.sparsity_group is not None:
                dist.destroy_process_group(self.sparsity_group)
