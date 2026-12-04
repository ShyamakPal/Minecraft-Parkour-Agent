"""Reward (owner: Matthew). Draft that follows PLAN.md section 2.

reward = REWARD_STEP                         every step
       + gamma * phi(s') - phi(s)            potential-based progress
       + REWARD_GOAL / REWARD_FAIL           on termination
phi(s) = -(distance along the checkpoint path to the goal)

"Distance along the path" = straight-line distance to the next unreached
checkpoint + the lengths of the remaining checkpoint-to-checkpoint segments to
the goal. Using the path instead of the straight line keeps the shaping from
pointing the agent off a ledge on courses that turn.

The functions are pure; PathReward just keeps the checkpoint index and the
previous potential between steps.
"""

from __future__ import annotations

import numpy as np

from .spec import CHECKPOINT_RADIUS, GAMMA, REWARD_FAIL, REWARD_GOAL, REWARD_STEP


def advance_checkpoint(pos, targets: list[np.ndarray], idx: int) -> int:
    """Move idx past every checkpoint the agent is standing near. The last
    target is the goal and is never skipped."""
    pos = np.asarray(pos)
    while idx < len(targets) - 1:
        t = targets[idx]
        horiz = np.hypot(pos[0] - t[0], pos[2] - t[2])
        if horiz <= CHECKPOINT_RADIUS and abs(pos[1] - t[1]) < 1.5:
            idx += 1
        else:
            break
    return idx


def path_distance(pos, targets: list[np.ndarray], idx: int) -> float:
    pos = np.asarray(pos)
    d = float(np.linalg.norm(targets[idx] - pos))
    for a, b in zip(targets[idx:-1], targets[idx + 1 :]):
        d += float(np.linalg.norm(b - a))
    return d


def shaped_reward(prev_phi: float, phi: float, event: str, gamma: float = GAMMA) -> float:
    """event: 'none' | 'goal' | 'fail' | 'timeout'"""
    r = REWARD_STEP + gamma * phi - prev_phi
    if event == "goal":
        r += REWARD_GOAL
    elif event == "fail":
        r += REWARD_FAIL
    return float(r)


class PathReward:
    def __init__(self, targets: list[np.ndarray], gamma: float = GAMMA) -> None:
        self.targets = targets
        self.gamma = gamma
        self.idx = 0
        self.phi = 0.0

    def reset(self, pos) -> None:
        self.idx = advance_checkpoint(pos, self.targets, 0)
        self.phi = -path_distance(pos, self.targets, self.idx)

    def step(self, pos, event: str) -> float:
        self.idx = advance_checkpoint(pos, self.targets, self.idx)
        phi = -path_distance(pos, self.targets, self.idx)
        r = shaped_reward(self.phi, phi, event, self.gamma)
        self.phi = phi
        return r

    @property
    def next_target(self) -> np.ndarray:
        return self.targets[self.idx]
