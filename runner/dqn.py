"""Live YOLO adapter for the existing prioritized Double DQN learner."""
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from agent.detection import SPLIT_TRAIN_CLASS_NAMES
from agent.rl.apex import PrioritizedReplay, make_learner, optimize
from agent.rl.learning import load_model, save_model
from agent.rl.observation import ObservationEncoder
from agent.state import ACTIONS, GameState, LaneEstimate, PlayerState, Track
from .policy import Decision, Tracker, lane_candidates, player_lane


MOVES = tuple("noop" if name == "NO_OP" else name.lower() for name in ACTIONS)
MAX_GAP = .25
WARMUP = 64


def observation(stamp, age, player, tracks):
    # Both positions and velocities are already normalized by the YOLO runner.
    lane = player_lane(player)
    state = GameState(timestamp=stamp, image_shape=(1, 1), observation_age=age,
                      player=PlayerState(bbox=player.xyxy if player else None,
                                         bbox_kind="yolo" if player else None,
                                         estimated_lane=lane))
    for t in tracks:
        kind = "blocking_train" if t.box.kind == "train" else t.box.kind
        candidates = lane_candidates(t.box, lane, player) if not t.missed else ()
        state.tracks.append(Track(
            id=t.id, class_id=SPLIT_TRAIN_CLASS_NAMES.index(kind),
            bbox=t.box.xyxy, confidence=t.box.score,
            first_seen=t.observed_at, last_seen=t.observed_at,
            missed=t.missed, velocity_y=t.speed,
            lane=LaneEstimate(candidates=candidates, status="PROVISIONAL")))
    return state


class DQNController:
    """Stage transitions until a recognized terminal. Never learn during evaluation."""

    def __init__(self, training, model=None, replay=None, seed=0):
        self.training = training
        if not training and model is None:
            raise ValueError("DQN evaluation requires a trained checkpoint")
        if replay and (not training or not model):
            raise ValueError("Replay requires a training checkpoint")
        self.model = load_model(model, replay=replay) if model else make_learner(50_000, seed)
        if training and model and not replay:
            self.model.replay_buffer = PrioritizedReplay(
                50_000, self.model.observation_space, self.model.action_space, device="cpu")
            self.model.replay_buffer_class = PrioritizedReplay
        if training and not isinstance(self.model.replay_buffer, PrioritizedReplay):
            raise ValueError("Expected a prioritized Ape-X replay file")
        if not training and self.model._n_updates < 1:
            raise ValueError("Refusing to evaluate an untrained checkpoint")
        self.rng = np.random.default_rng([seed, self.model.num_timesteps])
        self.initial_updates = self.model._n_updates
        self.transitions = self.deaths = self.discarded = 0
        self.batch = []
        self.encoder = ObservationEncoder()
        self.tracker = Tracker()
        self.training_ms = {"replay_insert": [], "optimizer": [], "target_sync": []}
        self.reset()
        # Warm the small CPU policy outside gameplay.
        self.greedy(np.zeros(self.model.observation_space.shape, dtype=np.float32))

    def reset(self):
        self.tracker.reset()
        self.encoder.reset()
        self.pending = self.candidate = None
        self.input_ready = None
        self.uncertain = False
        self.previous = 0

    def interrupt(self):
        self.discarded += len(self.batch)
        self.batch.clear()
        self.reset()

    def greedy(self, vector):
        with torch.inference_mode():
            q = self.model.q_net(torch.from_numpy(vector).unsqueeze(0))
            if not torch.isfinite(q).all():
                raise ValueError("Nonfinite DQN output")
            return int(q.argmax(dim=1).item())

    def _finish(self, stamp, after, terminal):
        if self.training and self.pending is not None:
            before, index, then, applied = self.pending
            dt = stamp - then
            if applied < stamp and 0 < dt <= MAX_GAP:
                reward = dt - float(terminal)
                self.batch.append((before, after, index, reward, terminal))
        self.pending = None

    def waiting(self, stamp):
        return self.pending is not None and stamp <= self.pending[3]

    def decide(self, stamp, now, player, boxes):
        self.input_ready = None
        if self.uncertain:
            self.reset()
        self.candidate = None
        if not 0 <= now - stamp <= .20:
            self.reset()
            return Decision("noop", "stale frame", None)
        if self.waiting(stamp):
            return Decision("noop", "frame predates action completion", None)
        if self.tracker.last is not None and not 0 < stamp - self.tracker.last <= MAX_GAP:
            self.reset()
        tracks = self.tracker.update(boxes, stamp)
        self.tracked = monotonic()
        state = observation(stamp, now - stamp, player, tracks)
        self.state_ready = monotonic()
        vector = self.encoder.encode(state, self.previous)
        self.input_ready = monotonic()
        self.input_bytes = vector.nbytes
        self._finish(stamp, vector, False)
        self.q_start = monotonic()
        index = self.greedy(vector)
        self.q_end = monotonic()
        reason = "dqn"
        if self.training:
            step = self.model.num_timesteps + len(self.batch)
            epsilon = max(.05, 1. - .95 * step / 10_000)
            if self.rng.random() < epsilon:
                index = int(self.rng.integers(len(MOVES)))
                reason = "explore"
        self.candidate = (vector, index, stamp)
        return Decision(MOVES[index], reason, state.player.estimated_lane)

    def applied(self, action, completed):
        if self.candidate is None:
            return
        vector, index, stamp = self.candidate
        self.candidate = None
        if action != MOVES[index] or not 0 <= completed - stamp <= .25:
            self.reset()
            return
        self.previous = index
        self.pending = (vector, index, stamp, completed)

    def end_round(self, stamp, inputs_ok):
        if not inputs_ok:
            self.interrupt()
            raise RuntimeError("Unmatched game input. Discarded the training round.")
        if self.pending:
            self._finish(stamp, np.zeros_like(self.pending[0]), True)
        self.reset()
        if not self.training:
            return
        # An interrupted trace without a timely terminal would teach only survival.
        if not self.batch or not self.batch[-1][-1]:
            self.interrupt()
            return
        model = self.model
        for before, after, action, reward, done in self.batch:
            start = monotonic()
            model.replay_buffer.add(before, after, np.array([action]), np.array([reward]),
                                    np.array([done]), [{}])
            self.training_ms["replay_insert"].append((monotonic()-start)*1000)
            model.num_timesteps += 1
            self.transitions += 1
            if model.replay_buffer.size() >= WARMUP and model.num_timesteps % 4 == 0:
                start = monotonic()
                optimize(model, self.rng)
                self.training_ms["optimizer"].append((monotonic()-start)*1000)
            if model.num_timesteps % 500 == 0:
                start = monotonic()
                model.q_net_target.load_state_dict(model.q_net.state_dict())
                self.training_ms["target_sync"].append((monotonic()-start)*1000)
        self.deaths += 1
        self.batch.clear()

    def report(self):
        return dict(transitions=self.transitions, terminal_transitions=self.deaths,
                    discarded=self.discarded + len(self.batch),
                    updates=self.model._n_updates - self.initial_updates,
                    total_updates=self.model._n_updates, steps=self.model.num_timesteps)

    def publish(self, folder):
        if not self.training or self.model._n_updates <= self.initial_updates:
            raise ValueError("No new optimizer updates. Collect more completed rounds.")
        self.greedy(np.zeros(self.model.observation_space.shape, dtype=np.float32))
        save_model(self.model, Path(folder) / "dqn")
