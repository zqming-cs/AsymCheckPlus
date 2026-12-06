from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import time
from statistics import mean, median, pstdev

import torch


PHASES = ("forward", "backward")


@dataclass(frozen=True)
class Communication:
    start: float
    end: float
    launch: float | None
    allgather: bool
    operation_id: int | None
    elements: int | None
    dtype: str | None


# Extract NCCL kernel timestamps and their CPU launch times.
def _trace_communications(events):
    launches = {event["args"]["correlation"]: event["ts"] for event in events
                if event.get("cat") in ("cuda_runtime", "cuda_driver") and "Launch" in event.get("name", "")
                and "correlation" in event.get("args", {})}
    communications = []
    for event in events:
        if event.get("cat") != "kernel" or "nccl" not in event["name"].lower():
            continue
        details = event.get("args", {})
        collective = details.get("Collective name", "").lower().replace("_", "")
        allgather = "allgather" in collective or "allgather" in event["name"].lower().replace("_", "")
        communications.append(Communication(
            event["ts"], event["ts"] + event["dur"], launches.get(details.get("correlation")),
            allgather, details.get("External id") or details.get("correlation"),
            details.get("In msg nelems"), details.get("dtype"),
        ))
    return sorted(communications, key=lambda kernel: kernel.start)


# Match GPU All-Gather operations to the ZeRO-3 hooks that launched them.
def _hook_buckets(hooks, communications):
    starts = [event["ts"] for event in hooks]
    buckets = {}
    for kernel in communications:
        if not kernel.allgather or kernel.launch is None or kernel.operation_id is None:
            continue
        index = bisect_right(starts, kernel.launch) - 1
        if index < 0:
            continue
        hook = hooks[index]
        if kernel.launch >= hook["ts"] + hook["dur"]:
            continue
        ordinal, module = map(int, hook["name"].rsplit("/", 2)[1:])
        key = (ordinal, module, kernel.operation_id, kernel.elements, kernel.dtype)
        previous = buckets.get(key)
        if previous is None:
            buckets[key] = (kernel.start, kernel.end)
        else:
            buckets[key] = (min(previous[0], kernel.start), max(previous[1], kernel.end))
    ordered = sorted(buckets.items(), key=lambda item: item[1][0])
    counts = Counter()
    result = []
    for (ordinal, module, _, elements, dtype), (start, end) in ordered:
        position = counts[ordinal]
        counts[ordinal] += 1
        identity = (ordinal, module, position, elements, dtype)
        result.append((identity, start, end))
    return result


# Count the time with no NCCL communication inside the gap.
def _idle_duration(start, end, communications):
    current = start
    idle = 0.0
    for kernel in communications:
        if kernel.start >= end:
            break
        if kernel.end <= current:
            continue
        idle += max(0.0, kernel.start - current)
        current = min(end, kernel.end)
    return idle + max(0.0, end - current)


# Compare the same bucket pairs across steps and calculate their gap statistics.
def _measure_windows(sections, fetches, kernels, tx_in_window=None):
    layouts, transitions, durations, kernel_counts, gather_counts, hook_counts = [], [], [], [], [], []
    phase_idle = []
    phase_tx = []
    for section in sorted(sections, key=lambda event: event["ts"]):
        start, duration = section["ts"], section["dur"]
        end = start + duration
        comm = [k for k in kernels if k.start < end and k.end > start]
        hooks = [h for h in fetches if start <= h["ts"] < end]
        buckets = _hook_buckets(hooks, comm)
        durations.append(duration)
        phase_idle.append(_idle_duration(start, end, comm))
        if tx_in_window is not None:
            phase_tx.append(tx_in_window(start, end))
        kernel_counts.append(len(comm))
        gather_counts.append(len(buckets))
        hook_counts.append(len(hooks))
        layout = tuple(key for key, _, _ in buckets)
        layouts.append(layout)
        gaps = {}
        for (left, _, left_end), (right, right_start, _) in zip(buckets, buckets[1:]):
            gap = max(0.0, right_start - left_end)
            idle = _idle_duration(left_end, right_start, comm) if gap else 0.0
            tx = tx_in_window(left_end, right_start) if tx_in_window is not None else None
            gaps[left, right] = (gap, idle, tx)
        transitions.append(gaps)

    # Use the most common bucket order. If there is a tie, use the latest one.
    # Calculate CV only from measurements of the same bucket pair.
    layout_counts = Counter(layouts)
    reference = max(reversed(layouts), key=layout_counts.get)
    windows = []
    last_hook = 0
    for ordinal, (left, right) in enumerate(zip(reference, reference[1:])):
        observed = [row[left, right] for row in transitions if (left, right) in row]
        gaps, idle, rates = zip(*observed)
        rates = [rate for rate in rates if rate is not None]
        average = mean(gaps)
        last_hook = max(last_hook, left[0])
        windows.append({"ordinal": ordinal, "left_bucket": left, "right_bucket": right,
                        "mean_bucket_gap_us": average, "average_us": average,
                        "mean_nccl_free_us": mean(idle),
                        "tx_bytes_per_s": mean(rates) if rates else None,
                        "bandwidth_samples": len(rates),
                        "safe_copy_us": 0.8 * sorted(idle)[(len(idle) - 1) // 4],
                        "cv": pstdev(gaps) / average if average and len(gaps) > 1 else None,
                        "samples": len(gaps), "fetch_hook": last_hook,
                        "copy_hook_available": last_hook < right[0]})

    source = "zero3_pre_hook_allgather_trace"
    if not any(window["average_us"] > 0 for window in windows):
        source = "phase_only_no_hook_gap"
        rates = [rate for rate in phase_tx if rate is not None]
        windows = [{"ordinal": 0, "average_us": mean(phase_idle), "cv": None,
                    "tx_bytes_per_s": mean(rates) if rates else None, "bandwidth_samples": len(rates),
                    "safe_copy_us": 0.8 * sorted(phase_idle)[(len(phase_idle) - 1) // 4],
                    "samples": len(phase_idle), "fetch_hook": 0, "copy_hook_available": False}]
    return {"profiled_steps": len(sections), "nccl_kernels_per_step": kernel_counts,
            "allgather_buckets_per_step": gather_counts, "fetch_hooks_per_step": hook_counts,
            "reference_layout_steps": layout_counts[reference], "average_phase_us": mean(durations),
            "idle_windows": windows, "source": source}


class IdleProfiler:
    # Store the CUDA device and output path for the trace.
    def __init__(self, device, trace):
        self.device = device
        self.trace = trace
        self.profiler = None
        self.report = None
        self.bandwidth = None
        self.bandwidth_report = None

    # Start a CPU and CUDA trace for the profiling steps.
    def start(self):
        if self.report is None and self.profiler is None:
            profiler = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
            ])
            profiler.__enter__()
            self.profiler = profiler
            if self.bandwidth is not None:
                with torch.profiler.record_function(f"AsymCheck/Clock/{time.time_ns() // 1000}"):
                    pass
                self.bandwidth.start()

    # Mark the forward or backward pass in the trace.
    @contextmanager
    def phase(self, phase):
        if self.profiler is None:
            yield
            return
        # Finish outstanding kernels at phase boundaries only during profiling.
        torch.cuda.synchronize(self.device)
        with torch.profiler.record_function(f"AsymCheck/{phase}"):
            yield
            torch.cuda.synchronize(self.device)

    # Mark a parameter fetch so its All-Gather can be matched later.
    def fetch(self, phase, index, module_id):
        if self.profiler is None:
            return nullcontext()
        return torch.profiler.record_function(f"AsymCheck/fetch/{phase}/{index}/{module_id}")

    # Save the trace and compute gap statistics for both passes.
    def finish(self, expected_steps, micro_batches=1):
        if self.profiler is None:
            return
        survey, self.bandwidth = self.bandwidth, None
        if survey is not None:
            survey.close()
        profiler, self.profiler = self.profiler, None
        profiler.__exit__(None, None, None)
        profiler.export_chrome_trace(str(self.trace))
        events = json.loads(self.trace.read_text())["traceEvents"]
        kernels = _trace_communications(events)
        tx_in_window = None
        if survey is not None:
            if not survey.samples:
                raise RuntimeError("The PCIe profiler collected no samples")
            marker = next(e for e in events if e.get("name", "").startswith("AsymCheck/Clock/"))
            offset = int(marker["name"].rsplit("/", 1)[1]) - marker["ts"]
            timestamps = [sample.timestamp_us for sample in survey.samples]
            def tx_in_window(start, end):
                return survey.window_tx(start + offset, end + offset, timestamps)

            path = self.trace.with_name(self.trace.stem + "-pcie.csv")
            survey.save(path)
            self.bandwidth_report = {"backend": survey.reader.name, "fallback": survey.fallback,
                                     "samples": len(survey.samples), "peak_bytes_per_s": survey.peak,
                                     "requested_sample_period_ms": survey.requested_period_ms,
                                     "sample_period_ms": survey.period_ms,
                                     "observed_sample_period_ms": median(b-a for a,b in zip(timestamps,timestamps[1:])) / 1000
                                     if len(timestamps) > 1 else None, "trace": str(path)}
        annotations = [event for event in events if event.get("cat") == "user_annotation" and "dur" in event]
        report = {}
        for phase in PHASES:
            sections = [event for event in annotations if event["name"] == f"AsymCheck/{phase}"]
            expected = expected_steps * micro_batches
            if len(sections) != expected:
                raise RuntimeError(f"Expected {expected} {phase} traces and got {len(sections)}")
            fetches = [event for event in annotations if event["name"].startswith(f"AsymCheck/fetch/{phase}/")]
            fetches.sort(key=lambda e: e["ts"])
            sections.sort(key=lambda event: event["ts"])
            # The snapshot is scheduled in the first micro-batch after an update.
            report[phase] = _measure_windows(sections[::micro_batches], fetches, kernels, tx_in_window)
            report[phase]["profiled_micro_batches"] = len(sections)
            if survey is not None:
                for window in report[phase]["idle_windows"]:
                    rate = window["tx_bytes_per_s"]
                    window["bandwidth_utilization"] = min(1.0, rate / survey.peak) if rate is not None else None
        self.report = report


# Estimate the startup cost and bandwidth of pinned GPU-to-CPU copies.
def measure_d2h(device, stream):
    small, large = 64 * 1024, 4 * 1024 * 1024
    source = torch.zeros(large, dtype=torch.uint8, device=device)
    target = torch.empty(large, dtype=torch.uint8, pin_memory=True)
    stream.wait_stream(torch.cuda.current_stream(device))
    timings = []
    with torch.cuda.stream(stream):
        for size in (small, large):
            values = []
            for _ in range(9):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                target[:size].copy_(source[:size], non_blocking=True)
                end.record()
                end.synchronize()
                values.append(start.elapsed_time(end) * 1000)
            timings.append(median(values[1:]))
    per_byte = max((timings[1] - timings[0]) / (large - small), timings[1] / large, 1e-9)
    return max(1.0, timings[0] - small * per_byte), per_byte


# Assign snapshot bytes to the measured gaps. Copy excess bytes at the update boundary.
def allocate_partitions(tensors, profile, d2h, peak=None):
    windows = [(phase, window) for phase in PHASES
               for window in profile[phase]["idle_windows"] if window["average_us"] > 0]
    total = sum(t.numel() * t.element_size() for t in tensors)
    weight = sum(window["average_us"] for _, window in windows)
    if total == 0:
        raise ValueError("Cannot allocate partitions from empty state")
    startup_us, us_per_byte = d2h
    slots = []
    for phase in PHASES:
        phase_windows = [window for name, window in windows if name == phase]
        duration = sum(window["average_us"] for window in phase_windows)
        phase_target = total * duration / weight if weight else 0
        available = []
        for window in phase_windows:
            rate = window["tx_bytes_per_s"]
            utilization = min(1.0, rate / peak) if peak and rate is not None else None
            window["bandwidth_utilization"] = utilization
            available.append(1.0 if utilization is None else 1.0 - utilization)
        adjusted = sum(window["average_us"] * free for window, free in zip(phase_windows, available))
        for window, free in zip(phase_windows, available):
            factor = window["average_us"] * free / adjusted if adjusted else 0.0
            if peak:
                window["sizing_factor"] = factor
                window["target_snapshot_bytes"] = phase_target * factor
            budget = window["safe_copy_us"] * free if window.get("copy_hook_available", True) else 0.0
            slots.append((phase, window["fetch_hook"], phase_target * factor, budget))
    slots.append(("boundary", -1, total, None))
    partitions = []
    index = offset = covered = 0
    for phase, hook, size, budget in slots:
        remaining = int(size)
        time_left = budget
        pieces = []
        while index < len(tensors) and remaining:
            tensor = tensors[index]
            if offset == tensor.numel():
                index, offset = index + 1, 0
                continue
            width = tensor.element_size()
            available = remaining
            if time_left is not None:
                available = min(available, max(0, int((time_left - startup_us) / us_per_byte)))
            count = min(available // width, tensor.numel() - offset)
            if not count:
                break
            pieces.append((index, offset, count))
            nbytes = width * count
            offset += count
            covered += nbytes
            remaining -= nbytes
            if time_left is not None:
                time_left -= startup_us + nbytes * us_per_byte
        if pieces:
            partitions.append((phase, hook, pieces, budget))
    if covered != total:
        raise RuntimeError("Snapshot partition plan did not cover the full local state")
    return partitions
