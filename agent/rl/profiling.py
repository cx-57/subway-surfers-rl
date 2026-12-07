"""Bounded actor latency samples and coordinator process-tree measurements."""
from collections import defaultdict, deque
import math
from time import monotonic

import numpy as np
import psutil


class Timings:
    def __init__(self, limit=2048):
        self.samples = defaultdict(lambda: deque(maxlen=limit))
        self.counts = defaultdict(int)
        self.maxima = {}

    def add(self, values):
        for key, value in values.items():
            if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                self.samples[key].append(value)
                self.counts[key] += 1
                self.maxima[key] = max(self.maxima.get(key, value), value)

    def summary(self):
        rows = {}
        for key, samples in self.samples.items():
            p50, p90, p95, p99 = (float(v) for v in np.percentile(samples, (50, 90, 95, 99)))
            rows[key] = dict(count=self.counts[key], samples=len(samples), median=p50,
                             p90=p90, p95=p95, p99=p99, maximum=self.maxima[key])
        return rows


class SystemProfile:
    """Sample process-tree RSS and CPU plus machine-wide memory and swap."""

    def __init__(self):
        self.samples = Timings()
        self.previous_cpu = {}
        self.previous_at = None
        self.first_swap = None

    def sample(self):
        now = monotonic()
        values = {}
        try:
            root = psutil.Process()
            rss, cpu = 0, {}
            for process in [root, *root.children(recursive=True)]:
                try:
                    cpu_time = process.cpu_times()
                    memory = process.memory_info().rss
                    cpu[(process.pid, process.create_time())] = cpu_time.user + cpu_time.system
                    rss += memory
                except (psutil.Error, OSError):
                    continue
            if cpu:
                values["tree_rss_mib"] = rss / 2**20
            if self.previous_at is not None and now > self.previous_at:
                common = cpu.keys() & self.previous_cpu.keys()
                if common:
                    used = sum(max(0, cpu[pid] - self.previous_cpu[pid]) for pid in common)
                    values["tree_cpu_percent"] = 100 * used / (now - self.previous_at)
            self.previous_cpu, self.previous_at = cpu, now
        except (psutil.Error, OSError):
            pass
        try:
            values["system_available_mib"] = psutil.virtual_memory().available / 2**20
            values["system_swap_used_mib"] = psutil.swap_memory().used / 2**20
            if self.first_swap is None:
                self.first_swap = values["system_swap_used_mib"]
        except (psutil.Error, OSError):
            pass
        self.samples.add(values)

    def summary(self):
        return dict(samples=self.samples.summary(), initial_system_swap_mib=self.first_swap,
                    cpu_basis="100% is one core; only processes visible in consecutive samples count",
                    rss_basis="Sum of process resident sets; shared pages may appear more than once")
