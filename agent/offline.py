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


def proximity_samples(path):
    """Retain missed/ambiguous observations for audits; never invent review labels."""
    samples = {}
    if Path(path).suffix == '.json':
        captured = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(captured, list):
            raise ValueError('Live capture JSON must contain an array of states')
        source = enumerate(captured, 1)
    else:
        source = rows(path)
    for _, row in source:
        state = row['state']
        frame_id = row.get('frame_id', row.get('image'))
        if frame_id is None:
            raise ValueError('Missing frame identifier or original image path')
        for track in state['tracks']:
            key = str(frame_id), track['id']
            if key in samples:
                raise ValueError(f'Duplicate frame/track: {key}')
            age = float(state['observation_age'])
            if not math.isfinite(age) or age < 0:
                raise ValueError('Invalid observation age')
            timestamp = float(state['timestamp'])
            max_age = float(state.get('max_observation_age', .5))
            if not math.isfinite(timestamp) or not math.isfinite(max_age) or max_age <= 0:
                raise ValueError('Invalid capture timestamp or freshness limit')
            samples[key] = dict(timestamp=state['timestamp'], class_id=track['class_id'],
                nearby=(None if state.get('nearby_track_ids') is None else
                        track['id'] in state['nearby_track_ids']),
                eligible=not (track.get('missed', False)
                              or track.get('association_ambiguous', False)
                              or not state.get('valid', True) or age > max_age),
                age=age)
    return samples


def score_proximity(samples, marks, *, log_sha256):
    """Score explicit frame labels; encounter timing requires independently reviewed clocks.

    event_timestamp is collision/required-intervention time on the log clock.
    Supply keyboard_latency_seconds only when measured. Age already includes
    capture/inference time, so subtract it once from threshold-to-event lead.
    """
    counts, seen, encounters, flips, leads, budgets = {}, set(), {}, [], [], []
    skipped = invalid = 0
    for mark in marks:
        if mark.get('log_sha256') != log_sha256:
            raise ValueError('Review CSV belongs to another recording')
        key = str(mark['frame_id']), int(mark['track_id'])
        if key not in samples or key in seen:
            raise ValueError(f'Unknown or duplicate frame/track: {key}')
        seen.add(key)
        label = str(mark.get('nearby', '')).strip()
        if not label:
            skipped += 1
            continue
        if label not in ('0', '1'):
            raise ValueError('Reviewed nearby must be 0 or 1; blank means unreviewed')
        s = samples[key]
        encounters.setdefault(key[1], []).append((s, mark))
        if not s['eligible'] or s['nearby'] is None:
            invalid += 1
            continue
        truth, pred = label == '1', s['nearby']
        outcome = ('true_positive' if pred else 'false_negative') if truth else (
                   'false_positive' if pred else 'true_negative')
        for group in ('overall', f'class_{s["class_id"]}'):
            counts.setdefault(group, Counter()).update([outcome])
    if not encounters:
        raise ValueError('No independently reviewed proximity labels')
    for observations in encounters.values():
        observations.sort(key=lambda pair: pair[0]['timestamp'])
        valid = [s for s, _ in observations if s['eligible'] and s['nearby'] is not None]
        flips.append(sum(a['nearby'] != b['nearby'] for a, b in zip(valid, valid[1:])))
        crossings = [s for s in valid if s['nearby']]
        events = {float(m['event_timestamp']) for _, m in observations if m.get('event_timestamp', '').strip()}
        if any(not math.isfinite(t) for t in events) or len(events) > 1:
            raise ValueError('Encounter event timestamps must be finite and consistent')
        latencies = {float(m['keyboard_latency_seconds']) for _, m in observations
                     if m.get('keyboard_latency_seconds', '').strip()}
        if any(not math.isfinite(t) or t < 0 for t in latencies) or len(latencies) > 1:
            raise ValueError('Keyboard latency must be finite, nonnegative and consistent')
        if crossings and events:
            first = crossings[0]
            lead = next(iter(events)) - first['timestamp']
            leads.append(lead)
            if latencies:
                budgets.append(lead - first['age'] - next(iter(latencies)))
    groups = {}
    for group, c in counts.items():
        tp, fp, fn = c['true_positive'], c['false_positive'], c['false_negative']
        groups[group] = dict({name: c[name] for name in
                             ('true_positive', 'false_positive', 'true_negative', 'false_negative')},
                            precision=tp / (tp + fp) if tp + fp else None,
                            recall=tp / (tp + fn) if tp + fn else None)
    return dict(groups=groups, encounters=len(encounters), unreviewed=skipped,
                ineligible_or_unknown=invalid, reviewed_sequence_flips=distribution(flips),
                threshold_to_event_seconds=distribution(leads),
                reaction_budget_seconds=distribution(budgets),
                note='Detected logged instances only; detection misses require separate labels. '
                     'First nearby among reviewed samples is interval-sampled, not exact crossing. '
                     'False positives/negatives alone do not prove premature/late intervention.')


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
