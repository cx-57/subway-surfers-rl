"""Verified UI lifecycle; gameplay decisions remain exclusively the learned CNN."""
from dataclasses import dataclass, field


def is_terminal(state):
    return state in ("game_over", "restart_ui", "restart_continue_ui") or state.startswith("terminal_")


@dataclass
class EpisodeClock:
    # Only contiguous, fresh HUD observations contribute time.
    max_gap: float = .25
    observed: float = 0.
    previous: float | None = None
    started: bool = False
    completed: list = field(default_factory=list)
    interrupted: list = field(default_factory=list)

    def gap(self):
        self.previous = None

    def update(self, state, stamp):
        if state == "gameplay_ui":
            self.started = True
            if self.previous is not None:
                delta = stamp - self.previous
                if 0 < delta <= self.max_gap:
                    self.observed += delta
            self.previous = stamp
            return False
        self.gap()
        if not self.started:
            return False
        if is_terminal(state):
            self.completed.append(self.observed)
            self.started, self.observed = False, 0.
            return True
        if state == "start_ui":
            # Returned to a menu without observing a terminal: not a completed run.
            self.interrupted.append(self.observed)
            self.started, self.observed = False, 0.
        return False


def menu_command(state, config):
    if state == "start_ui":
        return next((c for c in config["reset_commands"] if c["type"] == "click"), None)
    if state == "restart_ui":
        return {"type": "click", **config["restart_ui"]["click"]}
    if state == "game_over" and "revive_dismiss" in config:
        return {"type": "click", **config["revive_dismiss"]}
    if state == "restart_continue_ui":
        return {"type": "key", "key": "Space"}
    # A high score marker alone is not permission to press Space. The matching
    # continue prompt is recognized separately, even on a static results screen.
    return None


@dataclass
class FrameSampler:
    """Sample on a compositor-time grid, not an accumulating arrival-time delay."""
    hz: float
    due: float | None = None
    digest: bytes | None = None

    def reset(self):
        self.due = None
        self.digest = None

    def accept(self, stamp, digest):
        if digest == self.digest or (self.due is not None and stamp < self.due - 1e-6):
            return False
        period = 1. / self.hz
        if self.due is None:
            self.due = stamp+period
        else:
            # Skip missed ticks rather than delivering a burst of old observations.
            missed = max(1, int((stamp-self.due)/period)+1)
            self.due += missed*period
            if self.due <= stamp+1e-6:
                self.due += period
        self.digest = digest
        return True


def dispatch_matches(windows, events, tolerance=.05):
    """Match a game-iframe key event to only one actual policy dispatch window."""
    pending = list(enumerate(events))
    for index, (start, end, key) in enumerate(windows):
        for i, (event, (stamp, observed)) in enumerate(pending):
            if observed == key and start-tolerance <= stamp <= end+tolerance:
                pending.pop(i)
                yield index, event
                break


def verified_dispatches(windows, events, tolerance=.05):
    return sum(1 for _ in dispatch_matches(windows, events, tolerance))


@dataclass
class GameplayProbe:
    """Measure only active game spans, including stalls/unknown frames in them."""
    started: float | None = None
    spans: list = field(default_factory=list)
    fresh: int = 0
    total: int = 0
    distinct: int = 0
    last_digest: bytes | None = None

    def _end(self, now):
        if self.started is not None:
            self.spans.append((self.started, now))
            self.started = None
            self.last_digest = None

    def observe(self, state, digest, now):
        if state == "gameplay_ui":
            if self.started is None:
                self.started = now
            self.total += 1
            self.fresh += 1
            if digest != self.last_digest:
                self.distinct += 1
                self.last_digest = digest
        elif state in ("unknown", "stale_capture"):
            # Retain the entire active interval in the denominator, so missing
            # HUD frames and stalled capture cannot artificially increase FPS.
            if self.started is not None:
                self.total += 1
        else:
            self._end(now)

    def finish(self, now, events, observed_seconds, min_fps):
        self._end(now)
        duration = sum(max(0., end-start) for start,end in self.spans)
        keys = sorted({key for stamp,key in events
                       if any(start <= stamp <= end for start,end in self.spans)})
        fps = self.distinct/max(duration,.001)
        fraction = self.fresh/max(self.total,1)
        errors = []
        if observed_seconds < 5:
            errors.append("need at least 5 observed gameplay seconds (start/restart a real round)")
        if fps < min_fps:
            errors.append(f"gameplay capture too slow: {fps:.1f} FPS (require {min_fps:.1f})")
        if fraction < .9:
            errors.append(f"only {fraction:.0%} of active-span frames were fresh recognized gameplay")
        if len(keys) < 2:
            errors.append("need at least two distinct trusted arrow keys received inside the game iframe")
        return {"active_span_seconds":duration,"observed_gameplay_seconds":observed_seconds,
                "distinct_fresh_fps":fps,"fresh_recognized_fraction":fraction,
                "distinct_received_keys":keys,"passed":not errors,"errors":errors}

    def recording_quality(self, now, events, demo, hz):
        """Reject contaminated demonstrations even if earlier preflight passed."""
        self._end(now)
        duration = sum(max(0., end-start) for start,end in self.spans)
        active_keys = sum(any(start-.05 <= stamp <= end+.05 for start,end in self.spans)
                          for stamp,_ in events)
        usable_fps = (demo or {}).get("usable",0)/max(duration,.001)
        mapped = (demo or {}).get("mapped",0)
        yield_fraction = min(1., mapped/max(active_keys,1))
        fraction = self.fresh/max(self.total,1)
        errors = []
        if usable_fps < hz*2/3:
            errors.append(f"usable recording rate {usable_fps:.1f} FPS (require {hz*2/3:.1f})")
        if fraction < .9:
            errors.append(f"only {fraction:.0%} of active-span frames were fresh recognized gameplay")
        if not active_keys or yield_fraction < .7:
            errors.append(f"only {mapped}/{active_keys} active key events aligned (require 70%)")
        return {"active_span_seconds":duration,"usable_fps":usable_fps,
                "aligned_fraction":yield_fraction,"active_keys":active_keys,
                "mapped_keys":mapped,"fresh_recognized_fraction":fraction,
                "passed":not errors,"errors":errors}
