import argparse
from bisect import bisect_left
import ctypes as ct
from contextlib import suppress
import csv
from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time
from uuid import uuid4


@dataclass(frozen=True)
class Sample:
    timestamp_us: int
    tx_bytes_per_s: int
    rx_bytes_per_s: int


class NvmlBandwidth:
    name = "nvml"

    def __init__(self, gpu_uuid):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self._call("nvmlInit_v2")
        try:
            self.device = ct.c_void_p()
            self._call("nvmlDeviceGetHandleByUUID", gpu_uuid.encode(), ct.byref(self.device))
            generation = self._read("nvmlDeviceGetMaxPcieLinkGeneration")
            lanes = self._read("nvmlDeviceGetMaxPcieLinkWidth")
            rate = (0, 2.5, 5, 8, 16, 32, 64)[generation]
            encoding = 0.8 if generation <= 2 else 128 / 130 if generation <= 5 else 242 / 256
            self.peak = int(rate * 1e9 * encoding * lanes / 8)
        except BaseException:
            self.close()
            raise

    def _call(self, function, *args):
        code = getattr(self.lib, function)(*args)
        if code:
            raise RuntimeError(f"{function} failed with NVML status {code}")

    def _read(self, function, *args):
        value = ct.c_uint()
        self._call(function, self.device, *args, ct.byref(value))
        return value.value

    def sample(self):
        start = time.time_ns()
        tx = self._read("nvmlDeviceGetPcieThroughput", 0)
        rx = self._read("nvmlDeviceGetPcieThroughput", 1)
        return Sample((start + time.time_ns()) // 2000, tx * 1024, rx * 1024)

    def close(self):
        self._call("nvmlShutdown")


class DcgmBandwidth:
    name = "dcgm"
    fields = (1009, 1010)

    def __init__(self, gpu_uuid, period_ms, host):
        binding_dir = os.environ.get("DCGM_PYTHON_PATH")
        if binding_dir:
            sys.path.insert(0, binding_dir)
        elif find_spec("dcgm_agent") is None:
            for path in ("/usr/share/datacenter-gpu-manager-4/bindings/python3", "/usr/local/dcgm/bindings/python3"):
                if (Path(path) / "dcgm_agent.py").is_file():
                    sys.path.insert(0, path)
                    break
        import dcgm_agent
        import dcgm_fields
        import dcgm_structs
        self.agent, self.entity = dcgm_agent, dcgm_fields.DCGM_FE_GPU
        self.handle = self.group = self.field_group = None
        self.embedded = False
        self.period_ms = period_ms
        lib_dir = os.environ.get("DCGM_LIBRARY_PATH")
        if lib_dir is None:
            install = Path.home() / ".local/opt/dcgm4"
            local = install / "usr/lib/x86_64-linux-gnu"
            if Path(dcgm_agent.__file__).resolve().is_relative_to(install) and (local / "libdcgm.so.4").is_file():
                lib_dir = str(local)
        dcgm_structs._dcgmInit(lib_dir)
        dcgm_agent.dcgmInit()
        try:
            if host != "embedded":
                try:
                    self.handle = dcgm_agent.dcgmConnect("127.0.0.1" if host == "auto" else host)
                except Exception:
                    if host != "auto":
                        raise
            if self.handle is None:
                self.handle = dcgm_agent.dcgmStartEmbedded(dcgm_structs.DCGM_OPERATION_MODE_AUTO)
                self.embedded = True
            for gpu_id in dcgm_agent.dcgmGetAllSupportedDevices(self.handle):
                actual = dcgm_agent.dcgmGetDeviceAttributes(self.handle, gpu_id).identifiers.uuid
                if isinstance(actual, bytes):
                    actual = actual.decode()
                if actual == gpu_uuid:
                    self.gpu_id = gpu_id
                    break
            else:
                raise RuntimeError(f"DCGM does not report profiling support for {gpu_uuid}")
            name = uuid4().hex[:12]
            self.group = dcgm_agent.dcgmGroupCreate(self.handle, dcgm_structs.DCGM_GROUP_EMPTY, f"plus-{name}")
            dcgm_agent.dcgmGroupAddDevice(self.handle, self.group, self.gpu_id)
            self.field_group = dcgm_agent.dcgmFieldGroupCreate(self.handle, self.fields, f"plus-pcie-{name}")
            try:
                self._watch_fields()
            except dcgm_structs.DCGMError as exc:
                if type(exc).__name__ != "DCGMError_WatchFrequency" or period_ms >= 100:
                    raise
                self.period_ms = 100
                self._watch_fields()
            dcgm_agent.dcgmUpdateAllFields(self.handle, True)
            deadline = time.monotonic() + max(0.6, 3 * self.period_ms / 1000)
            while self.sample() is None:
                if time.monotonic() >= deadline:
                    raise RuntimeError("DCGM fields 1009 and 1010 have no usable samples")
                time.sleep(0.02)
        except BaseException:
            self.close()
            raise

    def _watch_fields(self):
        self.agent.dcgmWatchFields(
            self.handle, self.group, self.field_group, int(self.period_ms * 1000), 30.0, 0,
        )

    def sample(self):
        fields = self.agent.dcgmEntityGetLatestValues(self.handle, self.entity, self.gpu_id, self.fields)
        if any(f.status or not f.ts or not 0 <= f.value.i64 < 10**13 for f in fields):
            return None
        return Sample(max(f.ts for f in fields), fields[0].value.i64, fields[1].value.i64)

    def close(self):
        if self.field_group is not None:
            with suppress(Exception):
                self.agent.dcgmUnwatchFields(self.handle, self.group, self.field_group)
            with suppress(Exception):
                self.agent.dcgmFieldGroupDestroy(self.handle, self.field_group)
        if self.group is not None:
            with suppress(Exception):
                self.agent.dcgmGroupDestroy(self.handle, self.group)
        if self.handle is not None:
            with suppress(Exception):
                if self.embedded:
                    self.agent.dcgmStopEmbedded(self.handle)
                else:
                    self.agent.dcgmDisconnect(self.handle)
        self.agent.dcgmShutdown()


class BandwidthProfile:
    # Read live PCIe rates and keep their wall-clock timestamps.
    def __init__(self, gpu_uuid, *, backend="auto", period_ms=10, dcgm_host="auto"):
        if backend not in ("auto", "dcgm", "nvml") or period_ms <= 0:
            raise ValueError("Use auto, dcgm or nvml with a positive sample period")
        self.period_ms = period_ms
        self.requested_period_ms = period_ms
        self.samples = []
        self.fallback = None
        self.error = None
        self.stop_event = Event()
        self.thread = None
        self.closed = False
        nvml = NvmlBandwidth(gpu_uuid)
        self.peak = nvml.peak
        self.reader = nvml
        if backend in ("auto", "dcgm"):
            try:
                self.reader = DcgmBandwidth(gpu_uuid, period_ms, dcgm_host)
            except Exception as exc:
                if backend == "dcgm":
                    nvml.close()
                    raise
                self.fallback = str(exc)
            else:
                self.period_ms = self.reader.period_ms
                nvml.close()

    def start(self):
        self.thread = Thread(target=self._sample, name="pcie-sampler", daemon=True)
        self.thread.start()

    def _sample(self):
        try:
            while not self.stop_event.is_set():
                value = self.reader.sample()
                if value is not None and (not self.samples or value.timestamp_us > self.samples[-1].timestamp_us):
                    self.samples.append(value)
                self.stop_event.wait(self.period_ms / 1000)
        except Exception as exc:
            self.error = exc

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        self.reader.close()
        if self.error is not None:
            raise RuntimeError("PCIe sampling failed") from self.error

    def window_tx(self, start_us, end_us, timestamps):
        if end_us <= start_us or not self.samples:
            return None
        left = bisect_left(timestamps, start_us)
        if self.reader.name == "dcgm":
            # DCGM reports a rate over the interval ending at each sample timestamp.
            weighted_rate = covered = 0.0
            for i in range(left, len(timestamps)):
                end = timestamps[i]
                begin = end - self.period_ms * 1000
                if i:
                    begin = max(begin, timestamps[i - 1])
                if begin >= end_us:
                    break
                overlap = max(0.0, min(end, end_us) - max(begin, start_us))
                weighted_rate += overlap * self.samples[i].tx_bytes_per_s
                covered += overlap
            if covered:
                return weighted_rate / covered
        right = bisect_left(timestamps, end_us)
        if left < right:
            return sum(s.tx_bytes_per_s for s in self.samples[left:right]) / (right - left)
        center = (start_us + end_us) / 2
        nearby = self.samples[max(0, left-1):min(left+1, len(self.samples))]
        closest = min(nearby, key=lambda s: abs(s.timestamp_us - center))
        if abs(closest.timestamp_us - center) <= max(20, self.period_ms*2) * 1000:
            return closest.tx_bytes_per_s
        return None

    def save(self, path):
        with Path(path).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("timestamp_us", "tx_bytes_per_s", "rx_bytes_per_s"))
            for s in self.samples:
                writer.writerow((s.timestamp_us, s.tx_bytes_per_s, s.rx_bytes_per_s))


def bandwidth_profile(gpu_uuid, seconds, output, **options):
    profile = BandwidthProfile(gpu_uuid, **options)
    profile.start()
    try:
        time.sleep(seconds)
    finally:
        profile.close()
    profile.save(output)
    if not profile.samples:
        raise RuntimeError("No PCIe samples were recorded")
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--backend", choices=("auto", "dcgm", "nvml"), default="auto")
    parser.add_argument("--period-ms", type=float, default=10)
    parser.add_argument("--dcgm-host", default="auto", help="DCGM host address, auto, or embedded")
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    profile = bandwidth_profile(args.gpu_uuid, args.seconds, args.output, backend=args.backend, period_ms=args.period_ms, dcgm_host=args.dcgm_host)
    print(f"{profile.reader.name}: {len(profile.samples)} samples, PCIe peak {profile.peak} bytes/s, "
          f"sampling period {profile.period_ms:g} ms (requested {profile.requested_period_ms:g} ms)")
    if profile.fallback:
        print(f"DCGM unavailable: {profile.fallback}")
