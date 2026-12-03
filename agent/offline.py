"""Read-only analysis of saved observations and policy evaluation episodes.

No capture, browser, keyboard, checkpoint loading or detector inference is used.
"""

from collections import Counter
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path
import random
import statistics


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(count=0, mean=None, median=None, p05=None, p95=None, maximum=None)

    def percentile(fraction):
        position = (len(values) - 1) * fraction
        low = int(position)
        high = min(low + 1, len(values) - 1)
        return values[low] + (values[high] - values[low]) * (position - low)

    return dict(count=len(values), mean=statistics.mean(values), median=percentile(.5),
                p05=percentile(.05), p95=percentile(.95), maximum=values[-1])


def number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return value


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                yield line_number, row
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


def restore_state(raw):
    # Historical logs may omit optional fields. Dataclass defaults preserve UNKNOWN.
    from agent.state import GameState, LaneEstimate, PlayerState, Track

    def arguments(cls, data):
        return {field.name: data[field.name] for field in fields(cls) if field.name in data}

    values = arguments(GameState, raw)
    values["image_shape"] = tuple(values["image_shape"])
    values["player"] = PlayerState(**arguments(PlayerState, raw["player"]))
    values["tracks"] = []
    for item in raw["tracks"]:
        track = arguments(Track, item)
        track["lane"] = LaneEstimate(**arguments(LaneEstimate, item["lane"]))
        values["tracks"].append(Track(**track))
    # Hazards/recommendations are intentionally not inputs to the RL encoder.
    values.pop("hazards", None)
    values.pop("recommendation", None)
    return GameState(**values)


def observation_report(path, replay_encoder=False, max_age=.5):
    count = visible = lanes = movements = stale = 0
    ages, intervals = [], []
    recommendations = Counter()
    previous = None
    vector_hash = hashlib.sha256()
    encoder = None
    encoder_schema = None
    if replay_encoder:
        from agent.rl.observation import ObservationEncoder, schema
        encoder = ObservationEncoder()
        encoder_schema = json.loads(json.dumps(schema()))
    for line, row in rows(path):
        try:
            state = row["state"]
            timestamp = number(state["timestamp"], "timestamp")
            age = number(state["observation_age"], "observation_age")
            if previous is not None:
                if timestamp <= previous:
                    raise ValueError("timestamps must strictly increase within a recording")
                intervals.append(timestamp - previous)
            previous = timestamp
            player = state["player"]
            present = player.get("bbox") is not None
            visible += present
            lane = player.get("lane")
            if lane is None and present:
                lane = player.get("estimated_lane")
            lanes += type(lane) is int and lane in (0, 1, 2)
            movements += player.get("movement") in ("RUNNING", "JUMPING", "ROLLING", "ON_TRAIN")
            recommendations[state["recommendation"]["action"]] += 1
            ages.append(age)
            stale += age > max_age
            if encoder is not None:
                vector = encoder.encode(restore_state(state))
                if vector.dtype.name != "float32" or not ((vector >= -1) & (vector <= 1)).all():
                    raise ValueError("RL vector violates dtype/bounds contract")
                if count == 0:
                    names = encoder_schema["fields"]
                    for name in ("dt", "player_velocity_known"):
                        if vector[names.index(name)] != 0:
                            raise ValueError("RL history was not reset at recording boundary")
                vector_hash.update(vector.astype("<f4", copy=False).tobytes())
            count += 1
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            raise ValueError(f"{path}:{line}: {error}") from error
    return dict(frames=count, player_visible_frames=visible, player_lane_available_frames=lanes,
                movement_available_frames=movements, stale_frames=stale,
                stale_fraction=stale / count if count else None,
                age_seconds=distribution(ages), interval_seconds=distribution(intervals),
                diagnostic_recommendations=dict(sorted(recommendations.items())),
                encoder_schema=encoder_schema,
                encoded_vectors_sha256=vector_hash.hexdigest() if encoder and count else None)


def mean_interval(values):
    """Seeded percentile bootstrap of episode means; unavailable for one episode."""
    if len(values) < 2:
        return None
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(1000))
    return [means[24], means[974]]


def evaluation_report(path):
    policies = {}
    seen = set()
    for line, row in rows(path):
        try:
            policy = row["policy"]
            if not isinstance(policy, str) or not policy:
                raise ValueError("policy must be a nonempty string")
            episode = row["episode"]
            if type(episode) is not int or episode < 0:
                raise ValueError("episode must be a nonnegative integer")
            key = (policy, episode)
            if key in seen:
                raise ValueError("duplicate policy/episode")
            seen.add(key)
            survival = number(row["survival_seconds"], "survival_seconds")
            reward = number(row["reward"], "reward", minimum=-math.inf)
            terminated, truncated = row["terminated"], row["truncated"]
            if type(terminated) is not bool or type(truncated) is not bool or not (terminated or truncated):
                raise ValueError("evaluation rows must describe completed episodes")
            group = policies.setdefault(policy, dict(survival=[], reward=[], truncations=0))
            group["survival"].append(survival)
            group["reward"].append(reward)
            group["truncations"] += truncated
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line}: {error}") from error
    return {policy: dict(survival_seconds=distribution(group["survival"]),
                         mean_survival_bootstrap_95_interval=mean_interval(group["survival"]),
                         reward=distribution(group["reward"]), truncations=group["truncations"])
            for policy, group in sorted(policies.items())}


def discover(inputs):
    found = set()
    for source in inputs:
        source = Path(source)
        if source.is_dir():
            for name in ("states.jsonl", "evaluation_episodes.jsonl"):
                found.update(source.rglob(name))
        elif source.is_file() and source.name in ("states.jsonl", "evaluation_episodes.jsonl"):
            found.add(source)
        else:
            raise ValueError(f"No supported recording at {source}")
    if not found:
        raise ValueError("No states.jsonl or evaluation_episodes.jsonl files found")
    return sorted({path.resolve() for path in found})


def build_report(inputs, replay_encoder=False, max_age=.5):
    number(max_age, "max_age")
    report = dict(format_version=1, replay_encoder=replay_encoder, max_age_seconds=max_age,
                  caveats=[
                      "Saved detections are reused; detector inference and live gameplay are not tested.",
                      "Lane/movement availability is not accuracy. Menus may be included without reviewed gameplay labels.",
                      "Diagnostic recommendations are not executed policy actions.",
                      "Encoder replay uses previous_action=NO_OP as an unknown-action placeholder; it is not training data.",
                      "Bootstrap intervals assume independent episodes; browser seeds do not reproduce game layouts.",
                      "Time-limited episodes are censored; recorded survival is not an uncensored lifetime estimate.",
                  ], sources=[], errors=[])
    for path in discover(inputs):
        item = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        try:
            if path.name == "states.jsonl":
                item["kind"] = "observations"
                item["summary"] = observation_report(path, replay_encoder, max_age)
                empty = item["summary"]["frames"] == 0
            else:
                item["kind"] = "evaluation"
                item["summary"] = evaluation_report(path)
                empty = not item["summary"]
            item["status"] = "empty" if empty else "ok"
        except (ValueError, OSError) as error:
            item["status"] = "error"
            item["error"] = str(error)
            report["errors"].append(str(error))
        report["sources"].append(item)
    return report


def compare_replay(report, baseline):
    """Exact feature regression only for the same bytes and observation schema."""
    if not report["replay_encoder"] or not baseline.get("replay_encoder"):
        return ["Both reports must enable encoder replay"]
    current = {item["path"]: item for item in report["sources"] if item["kind"] == "observations"}
    old = {item["path"]: item for item in baseline["sources"] if item["kind"] == "observations"}
    errors = []
    if not current or current.keys() != old.keys():
        errors.append("Baseline observation source set differs")
    for path in current.keys() & old.keys():
        item, before = current[path], old[path]
        if item["status"] != "ok" or before["status"] != "ok":
            errors.append(f"Cannot compare empty/invalid recording: {path}")
        elif item["sha256"] != before["sha256"]:
            errors.append(f"Source bytes changed: {path}")
        elif item["summary"]["encoder_schema"] != before["summary"]["encoder_schema"]:
            errors.append(f"Encoder schema changed: {path}")
        elif item["summary"]["encoded_vectors_sha256"] != before["summary"]["encoded_vectors_sha256"]:
            errors.append(f"Encoded features changed: {path}")
    return sorted(errors)


def markdown_report(report):
    lines = ["# Offline evaluation", "", "| Recording | Status | Frames / episodes | p95 age (ms) |",
             "| --- | --- | ---: | ---: |"]
    for source in report["sources"]:
        summary = source.get("summary", {})
        if source["kind"] == "observations":
            count = summary.get("frames", 0)
            age = summary.get("age_seconds", {}).get("p95")
            age = "—" if age is None else f"{age * 1000:.1f}"
        else:
            count = sum(group["survival_seconds"]["count"] for group in summary.values())
            age = "—"
        lines.append(f"| {source['path']} | {source['status']} | {count} | {age} |")
    lines.extend(["", "## Observation availability", "",
                  "These counts include all logged frames, including any menus. They are not accuracy scores.", "",
                  "| Recording | Player visible | Lane available | Movement available | Stale |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for source in report["sources"]:
        if source["kind"] == "observations" and source["status"] == "ok":
            summary = source["summary"]
            lines.append(f"| {Path(source['path']).parent.name} | {summary['player_visible_frames']} | "
                         f"{summary['player_lane_available_frames']} | {summary['movement_available_frames']} | "
                         f"{summary['stale_frames']} |")
    for source in report["sources"]:
        if source["kind"] != "evaluation" or source["status"] != "ok":
            continue
        lines.extend(["", f"## Policies: {Path(source['path']).parent.name}", "",
                      "| Policy | Episodes | Mean survival (s) | Median (s) | p95 (s) | Mean 95% bootstrap interval | Truncated |",
                      "| --- | ---: | ---: | ---: | ---: | --- | ---: |"])
        for policy, group in source["summary"].items():
            survival = group["survival_seconds"]
            interval = group["mean_survival_bootstrap_95_interval"]
            interval = "unavailable" if interval is None else f"{interval[0]:.3f}–{interval[1]:.3f}"
            lines.append(f"| {policy} | {survival['count']} | {survival['mean']:.3f} | "
                         f"{survival['median']:.3f} | {survival['p95']:.3f} | {interval} | {group['truncations']} |")
    lines.extend(["", "## Interpretation", ""] + [f"- {caveat}" for caveat in report["caveats"]])
    if report["errors"]:
        lines.extend(["", "## Failed checks", ""] + [f"- {error}" for error in report["errors"]])
    return "\n".join(lines) + "\n"


def lane_samples(path):
    """Index active, logged detections by exact frame and persistent track ID."""
    samples = {}
    for _, row in rows(path):
        state = row["state"]
        nearby = state.get("nearby_track_ids")
        for track in state["tracks"]:
            if track["missed"]:
                continue
            key = str(row["frame_id"]), track["id"]
            if key in samples:
                raise ValueError(f"Duplicate logged frame/track pair: {key}")
            candidates = tuple(track["lane"]["candidates"])
            if any(type(lane) is not int or lane not in (0, 1, 2) for lane in candidates):
                raise ValueError(f"Invalid logged lane candidates: {key}")
            distance = "unknown" if nearby is None else "nearby" if track["id"] in nearby else "distant"
            samples[key] = dict(timestamp=state["timestamp"], class_id=track["class_id"],
                                bbox=track["bbox"], distance=distance,
                                candidates=tuple(sorted(set(candidates))),
                                association_ambiguous=track.get("association_ambiguous", False))
    return samples


def score_lanes(samples, marks, *, log_sha256=None):
    """Score only explicitly reviewed, detected instances; no inferred ground truth."""
    counts = {}
    seen = set()
    unreviewed = 0
    for mark in marks:
        if log_sha256 is not None and mark.get("log_sha256") != log_sha256:
            raise ValueError("Review CSV belongs to another recording or lacks its log hash")
        key = str(mark["frame_id"]), int(mark["track_id"])
        if key not in samples or key in seen:
            raise ValueError(f"Unknown or duplicate reviewed frame/track: {key}")
        seen.add(key)
        lane_text = str(mark["lane"]).strip()
        if not lane_text:
            unreviewed += 1
            continue
        if lane_text not in ("0", "1", "2"):
            raise ValueError(f"Reviewed lane must be 0, 1 or 2: {key}")
        lane = int(lane_text)
        sample = samples[key]
        candidates = sample["candidates"]
        singleton = len(candidates) == 1 and not sample["association_ambiguous"]
        hit = lane in candidates
        for group in ("overall", sample["distance"], f'class_{sample["class_id"]}',
                      f'{sample["distance"]}_class_{sample["class_id"]}'):
            count = counts.setdefault(group, Counter())
            count.update(reviewed=1, singleton=int(singleton),
                         correct_singleton=int(singleton and hit),
                         candidate_hit=int(hit), ambiguous=int(len(candidates) > 1
                                                             or sample["association_ambiguous"]),
                         unlocated=int(not candidates))
    if "overall" not in counts:
        raise ValueError("No manually reviewed lanes")
    report = {}
    for group, c in counts.items():
        report[group] = dict(c, singleton_coverage=c["singleton"] / c["reviewed"],
                             unique_lane_accuracy=c["correct_singleton"] / c["reviewed"],
                             singleton_accuracy=(c["correct_singleton"] / c["singleton"]
                                                 if c["singleton"] else None),
                             candidate_recall=c["candidate_hit"] / c["reviewed"])
    return dict(note="Detected instances only; candidate recall is not unique physical-lane accuracy.",
                logged_instances=len(samples), unreviewed_template_rows=unreviewed,
                groups=report)
