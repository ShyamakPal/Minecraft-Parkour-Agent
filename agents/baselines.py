"""Baselines (owner: Jack): random and rule-based.

Both read only the observation vector, so they run unchanged on the mock env and
on ParkourVecEnv, with no access to the bot's raw state. The interface matches
SB3's: predict(obs_batch, deterministic=True) -> (actions, None).
"""

from __future__ import annotations

import math

import numpy as np

from parkour_env.obs import grid_view
from parkour_env.spec import (
    CELL_GOAL,
    CELL_SOLID,
    LAT_CENTER,
    NUM_ACTIONS,
    OBS_SLICES,
    TURN_DEGREES,
    V_FEET,
    V_UNDER_FEET,
    Action,
)

# Jump once the agent is past the middle of its block (sub-block forward > EDGE).
# Tuned on the mock env: 0.0 clears all six draft courses, 0.2 already misses
# many jumps because one 2-tick sprint step covers ~0.56 blocks.
EDGE = 0.0


def _is_ground(v: float) -> bool:
    return v in (CELL_SOLID, CELL_GOAL)


class RandomAgent:
    name = "random"

    def __init__(self, seed: int | None = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        return self.rng.integers(NUM_ACTIONS, size=len(obs)), None


class RuleBasedAgent:
    """Face the next checkpoint, sprint, and jump at the edge of a gap:
    a forward jump for a 1-block gap or a step up, a sprint-jump otherwise.
    It knows nothing about lava beyond "not ground", and does not plan turns,
    so courses that need a turn mid-air or a run-up should beat it."""

    name = "rule_based"

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        return np.array([self._act(o) for o in np.atleast_2d(obs)]), None

    def _act(self, o: np.ndarray) -> int:
        right, _, fwd = o[OBS_SLICES["checkpoint"]]
        angle = math.degrees(math.atan2(right, fwd))
        if angle > TURN_DEGREES / 2:
            return int(Action.TURN_RIGHT)
        if angle < -TURN_DEGREES / 2:
            return int(Action.TURN_LEFT)

        on_ground = o[OBS_SLICES["flags"]][0] > 0.5
        if not on_ground:
            return int(Action.SPRINT)

        g = grid_view(o)[LAT_CENTER]  # [vert, fwd] straight ahead
        sub_fwd = o[OBS_SLICES["subblock"]][0]
        if _is_ground(g[V_FEET, 1]):  # block at foot level ahead: step up
            return int(Action.FORWARD_JUMP)
        if not _is_ground(g[V_UNDER_FEET, 1]):  # gap (air or lava) ahead
            if sub_fwd < EDGE:
                return int(Action.FORWARD)  # slow down and creep to the edge
            landing = next(
                (f for f in range(2, g.shape[1]) if _is_ground(g[V_UNDER_FEET, f]) or _is_ground(g[V_FEET, f])),
                None,
            )
            if landing == 2:
                return int(Action.FORWARD_JUMP)
            return int(Action.SPRINT_JUMP)
        return int(Action.SPRINT)
