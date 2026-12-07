"""Bounded actor latency samples and coordinator process-tree measurements."""
from collections import defaultdict, deque
import math
import re
import subprocess
import sys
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


class SustainedWindow:
    """Measure contributions in fixed one-minute slices after all actors are ready."""

    def __init__(self, actor_count, duration):
        self.actor_count = actor_count
        self.duration = duration
        self.first_at = {}
        self.after_deadline = set()
        self.started = None
        self.bucket_count = math.ceil(duration / 60)
        self.counts = defaultdict(lambda: [0] * actor_count)
        self.max_ages = defaultdict(lambda: [None] * actor_count)

    def add(self, actor, recorded_at, age_ms=None):
        self.first_at.setdefault(actor, recorded_at)
        if self.started is None:
            if len(self.first_at) != self.actor_count:
                return
            self.started = max(self.first_at.values())
        elapsed = recorded_at - self.started
        if elapsed < 0:
            return
        if elapsed >= self.duration:
            self.after_deadline.add(actor)
            return
        bucket = int(elapsed // 60)
        self.counts[bucket][actor] += 1
        if age_ms is not None:
            previous = self.max_ages[bucket][actor]
            self.max_ages[bucket][actor] = age_ms if previous is None else max(previous, age_ms)

    @property
    def ended(self):
        return len(self.after_deadline) == self.actor_count

    @property
    def complete(self):
        return (self.ended and len(self.counts) == self.bucket_count
                and all(all(bucket) for bucket in self.counts.values()))

    def summary(self, now):
        seconds = 0.0 if self.started is None else min(self.duration, now - self.started)
        totals = [sum(bucket[i] for bucket in self.counts.values()) for i in range(self.actor_count)]
        return dict(requested_seconds=self.duration, measured_seconds=seconds, complete=self.complete,
                    actors_after_deadline=sorted(self.after_deadline),
                    valid_steps_by_actor=totals,
                    valid_steps_per_second_by_actor=[n / seconds for n in totals] if seconds else None,
                    aggregate_valid_steps_per_second=sum(totals) / seconds if seconds else None,
                    buckets=[dict(offset_seconds=i * 60,
                                  measured_seconds=min(60, seconds - i * 60),
                                  valid_steps_by_actor=self.counts.get(i, [0] * self.actor_count),
                                  max_observation_age_ms=self.max_ages.get(i, [None] * self.actor_count))
                             for i in range(math.ceil(seconds / 60))])


def macos_gpu_percent():
    """Read the Apple Silicon system-wide utilization counter when available."""
    try:
        result = subprocess.run(
            ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-l"],
            capture_output=True, text=True, timeout=0.15, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r'"Device Utilization %"=(\d+)', result.stdout)
    return int(match[1]) if match else None


class SystemProfile:
    """Sample process-tree RSS and CPU plus machine-wide memory and swap."""

    def __init__(self, sample_gpu=False):
        self.samples = Timings()
        self.previous_cpu = {}
        self.previous_at = None
        self.first_swap = None
        self.sample_gpu = sample_gpu and sys.platform == "darwin"
        self.next_gpu_sample = 0.0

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
        if self.sample_gpu and now >= self.next_gpu_sample:
            values["system_gpu_utilization_percent"] = macos_gpu_percent()
            self.next_gpu_sample = now + 5
        self.samples.add(values)

    def summary(self):
        return dict(samples=self.samples.summary(), initial_system_swap_mib=self.first_swap,
                    cpu_basis="100% is one core; only processes visible in consecutive samples count",
                    gpu_basis="Machine-wide Apple Silicon IORegistry sample, when available",
                    rss_basis="Sum of process resident sets; shared pages may appear more than once")
