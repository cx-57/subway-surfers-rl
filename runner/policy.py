"""Geometry and reactive decision-making. All boxes are normalized to the game crop."""
from dataclasses import dataclass
from math import inf, isfinite

KEYS = {"left": "ArrowLeft", "right": "ArrowRight", "jump": "ArrowUp", "roll": "ArrowDown"}
PLAYER_CENTERS = (.4453, .5030, .5517)
TRAINS = {"train", "blocking_train", "ramp_train"}
JUMPABLE = {"ground_barrier", "bush", "small_obstacle"}


@dataclass(frozen=True)
class Box:
    kind: str
    score: float
    xyxy: tuple[float, float, float, float]

    @property
    def x(self):
        return (self.xyxy[0] + self.xyxy[2]) / 2

    @property
    def bottom(self):
        return self.xyxy[3]

    @property
    def width(self):
        return self.xyxy[2] - self.xyxy[0]


@dataclass(frozen=True)
class Track:
    id: int
    box: Box
    speed: float | None
    previous_bottom: float | None
    observed_at: float = 0.0
    missed: bool = False


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    lane: int | None
    costs: tuple[float, ...] = ()
    targets: tuple[int, ...] = ()


def player_lane(box):
    if box is None or box.score < .25:
        return None
    x = box.x
    if min(abs(x - .468), abs(x - .523)) <= .010:
        return None
    lane = min(range(3), key=lambda i: abs(x - PLAYER_CENTERS[i]))
    return lane if abs(x - PLAYER_CENTERS[lane]) <= .035 else None


def lane_candidates(box, lane=None, player=None):
    """Camera-relative projection, with a boundary uncertainty band.

    Existing audited screen geometry is only a prior, not physical track truth.
    Player displacement compensates for the camera following lateral motion.
    """
    depth = max(0., min(1., (box.bottom - .20) / .65))
    center = .5 - .04 * max(0., min(1., (.65 - box.bottom) / .33))
    spacing = .20 * max(.20, depth)
    if player is not None and lane is not None:
        # Approximate camera displacement from the reviewed player anchors.
        # Scale by depth: nearby world objects shift more than distant ones.
        shift = (PLAYER_CENTERS[lane] - PLAYER_CENTERS[1]) * (1.0 + depth)
        center -= shift
    relative = (box.x - center) / spacing + 1
    nearest = max(0, min(2, round(relative)))
    candidates = {nearest}
    for boundary in (.5, 1.5):
        if abs(relative - boundary) <= .18:
            candidates.update((int(boundary), int(boundary) + 1))
    return tuple(sorted(candidates))


class Tracker:
    """One-to-one short-lived association; never claims metric depth or exact TTC."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = []
        self.last = None
        self.next_id = 0

    def update(self, boxes, stamp):
        dt = stamp - self.last if self.last is not None else 0
        old = self.previous if 0 < dt <= .40 else []
        # Greedy globally sorted matching avoids matching one detection twice.
        pairs = []
        for i, prior in enumerate(old):
            for j, box in enumerate(boxes):
                if prior.box.kind != box.kind:
                    continue
                dx = abs(prior.box.x - box.x)
                dy = abs(prior.box.bottom - box.bottom)
                if dx <= .09 and dy <= .18:
                    pairs.append((dx + .65 * dy, i, j))
        matched, used = {}, set()
        for _, i, j in sorted(pairs):
            if i not in used and j not in matched:
                matched[j] = old[i]
                used.add(i)
        tracks = []
        for j, box in enumerate(boxes):
            if j not in matched:
                track = Track(self.next_id, box, None, None, stamp)
                self.next_id += 1
            else:
                prior = matched[j]
                velocity = (box.bottom - prior.box.bottom) / max(.001, stamp-prior.observed_at)
                velocity = max(-1., min(2., velocity))
                if prior.speed is not None:
                    velocity = .55 * velocity + .45 * prior.speed
                track = Track(prior.id, box, velocity, prior.box.bottom, stamp)
            tracks.append(track)
        # A single missed detection must not instantly create a free lane.
        # Retain a short-lived track as a blocking hypothesis, never as
        # fresh evidence to initiate a movement.
        for i, prior in enumerate(old):
            if i not in used and stamp-prior.observed_at <= .22:
                tracks.append(Track(prior.id, prior.box, prior.speed,
                                    prior.previous_bottom, prior.observed_at, True))
        self.previous, self.last = tracks, stamp
        return tracks


@dataclass(frozen=True)
class Hazard:
    track: Track
    lanes: tuple[int, ...]
    urgency: float
    imminent: bool


def hazard(track, lane, player, age=0.0):
    box = track.box
    # Apparent approach time only; the detector box bottom is not a verified footprint.
    gate = .53 if box.kind in TRAINS else .58
    width_min = .068 if box.kind in TRAINS else .035
    # The visible runner on the ground has a bottom near .80-.84 in the prior captures.
    # Do not change the contact line based on a jumping or occluded runner.
    remaining = max(0., .80 - box.bottom)
    ttc = remaining / track.speed if track.speed is not None and track.speed > .06 else inf
    ttc = max(0., ttc - age)
    visible = box.bottom >= .37 and box.width >= width_min
    imminent = visible and (box.bottom >= gate or ttc <= .68)
    # Treat a far object as a route-planning constraint, not an immediate trigger.
    urgency = min(1.5, max(0., (box.bottom - .35) / .40))
    if isfinite(ttc):
        urgency = max(urgency, min(1.5, .65 / max(.15, ttc)))
    return Hazard(track, lane_candidates(box, lane, player), urgency if visible else 0., imminent)


class Controller:
    """Choose an adjacent clear lane first; jump/roll only for compatible obstacles."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.tracker = Tracker()
        self.last_stamp = None
        self.lane = None
        self.streak = 0
        self.pending = None
        self.last_input = -inf
        self.vertical_until = -inf
        self.served = set()

    def decide(self, stamp, now, player, boxes):
        if not isfinite(stamp) or not isfinite(now) or now < stamp or now - stamp > .20:
            return Decision("noop", "stale frame", None)
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return Decision("noop", "duplicate frame", None)
        if self.last_stamp is not None and stamp - self.last_stamp > .40:
            self.reset()
        self.last_stamp = stamp
        lane = player_lane(player)
        if lane == self.lane and lane is not None:
            self.streak += 1
        else:
            self.lane, self.streak = lane, 1
        tracks = self.tracker.update(boxes, stamp)
        self.served.intersection_update(t.id for t in tracks)
        if self.pending is not None:
            target, deadline = self.pending
            if lane == target and self.streak >= 2:
                self.pending = None
            elif now < deadline:
                return Decision("noop", "awaiting visually observed lane change", lane)
            else:
                self.pending = None
                self.streak = 1
        if lane is None or self.streak < 2:
            return Decision("noop", "player lane unconfirmed", lane)
        hazards = [hazard(t, lane, player, now - t.observed_at) for t in tracks]
        costs = [0., 0., 0.]
        for h in hazards:
            for candidate in h.lanes:
                costs[candidate] = max(costs[candidate], h.urgency)
        threats = [h for h in hazards if lane in h.lanes and h.imminent and not h.track.missed and h.track.id not in self.served]
        if not threats:
            return Decision("noop", "no imminent obstacle in current lane", lane, tuple(costs))
        threats.sort(key=lambda h: h.urgency, reverse=True)
        target = tuple(h.track.id for h in threats)
        if now - self.last_input < .10:
            return Decision("noop", "input cooldown", lane, tuple(costs), target)
        neighbors = [n for n in (lane - 1, lane + 1) if 0 <= n <= 2]
        # Never steer into a nearby obstacle, even when its lane assignment is ambiguous.
        clear = [n for n in neighbors
                 if not any(h.imminent and n in h.lanes for h in hazards)
                 and costs[n] < .65]
        if clear:
            dest = min(clear, key=lambda n: (costs[n], abs(n - 1), n))
            return Decision("left" if dest < lane else "right", "avoid imminent obstacle",
                            lane, tuple(costs), target)
        kinds = {h.track.box.kind for h in threats}
        if now >= self.vertical_until and kinds <= JUMPABLE:
            # Trigger vertical moves later than lateral moves; early jumps land into barriers.
            if any(h.track.box.bottom >= .63 or (h.track.speed or 0) > .06
                   and (.80 - h.track.box.bottom) / h.track.speed <= .40 for h in threats):
                return Decision("jump", "jumpable obstacle, adjacent lanes occupied",
                                lane, tuple(costs), target)
        if now >= self.vertical_until and kinds == {"overhead_barrier"}:
            if any(h.track.box.bottom >= .60 or (h.track.speed or 0) > .06
                   and (.80 - h.track.box.bottom) / h.track.speed <= .40 for h in threats):
                return Decision("roll", "overhead obstacle, adjacent lanes occupied",
                                lane, tuple(costs), target)
        return Decision("noop", "no verified clear move", lane, tuple(costs), target)

    def issued(self, decision, now):
        """Update only after successful browser input; do not infer physical movement."""
        if decision.action == "noop":
            return
        self.last_input = now
        if decision.action in ("left", "right"):
            self.pending = (decision.lane + (-1 if decision.action == "left" else 1), now + .40)
        else:
            self.vertical_until = now + .65
            self.served.update(decision.targets)
