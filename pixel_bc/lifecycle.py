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


def verified_dispatches(windows, events, tolerance=.05):
    """Match a game-iframe key event to only one actual policy dispatch window."""
    pending = list(events)
    matched = 0
    for start, end, key in windows:
        for i, (stamp, observed) in enumerate(pending):
            if observed == key and start-tolerance <= stamp <= end+tolerance:
                matched += 1
                pending.pop(i)
                break
    return matched
