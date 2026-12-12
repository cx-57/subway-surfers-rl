"""Select observations where a visible blocking train occupies the player's lane."""

from agent.lanes import screen_lane_candidates
from agent.state import LaneEstimate


def player_lane(state):
    player = state.player
    return player.lane if player.lane is not None else player.estimated_lane


def correct_train_lanes(state):
    """Account for the camera following an outer-lane player."""
    lane = player_lane(state)
    if lane not in (0, 2):
        return
    height, width = state.image_shape
    shift = (lane - 1) * .075 * width
    for track in state.tracks:
        left, top, right, bottom = track.bbox
        if (track.class_id == 0 and not track.missed and not track.association_ambiguous
                and track.lane.status != "KNOWN" and 0 < left < right < width - 2
                and .035 * width < right - left <= .21 * width
                and .36 * height <= bottom <= .74 * height):
            candidates = screen_lane_candidates((left + shift, top, right + shift, bottom),
                                                state.image_shape)
            track.lane = LaneEstimate(candidates, "ESTIMATED", "Camera-adjusted train position")


def blocking_train(state):
    lane = player_lane(state)
    if lane is None or state.player.bbox is None:
        return False
    height, width = state.image_shape
    return any(
        track.class_id == 0 and not track.missed and not track.association_ambiguous
        and track.lane.candidates == (lane,)
        and .34 * height <= track.bbox[3] <= .86 * height
        and .035 * width < track.bbox[2] - track.bbox[0] <= .23 * width
        for track in state.tracks
    )


def dodge_action(model, clone, state, observation, clone_observation=None):
    if clone is None or not blocking_train(state):
        return int(model.predict(observation, deterministic=True)[0])

    import torch

    lane = player_lane(state)
    allowed = (0, 2) if lane == 0 else (0, 1) if lane == 2 else (0, 1, 2)
    with torch.inference_mode():
        scores = clone.q_net(torch.from_numpy(clone_observation[None, :]))[0]
    return max(allowed, key=lambda action: float(scores[action]))
