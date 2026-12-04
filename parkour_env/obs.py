"""Observation builder (owner: Matthew). Draft that follows PLAN.md section 2,
written so the mock env and baselines could be built now. Replace or edit freely;
the spec itself (sizes, order, scaling) lives in spec.py.

Everything here is a pure function of the bot's state plus a block lookup, so the
same code serves the mock env and the real ParkourVecEnv.

    obs = build_obs(pos, vel, yaw, on_ground, sprinting,
                    next_target, goal_target, prev_action, cell_at)

cell_at(x, y, z) takes FLOAT world coordinates and returns the cell value
(spec.CELL_AIR / SOLID / HAZARD / GOAL) of the block containing that point.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .spec import (
    GRID_FWD,
    GRID_LAT,
    GRID_SHAPE,
    GRID_VERT,
    NUM_ACTIONS,
    OBS_DIM,
    OBS_SLICES,
    POS_SCALE,
    VEL_SCALE,
)

CellFn = Callable[[float, float, float], float]


def forward_vec(yaw_deg: float) -> np.ndarray:
    """(x, z) unit vector the agent faces."""
    r = math.radians(yaw_deg)
    return np.array([-math.sin(r), math.cos(r)])


def right_vec(yaw_deg: float) -> np.ndarray:
    """(x, z) unit vector to the agent's right."""
    r = math.radians(yaw_deg)
    return np.array([-math.cos(r), -math.sin(r)])


def to_agent_frame(d: np.ndarray, yaw_deg: float) -> np.ndarray:
    """World offset (dx, dy, dz) -> (right, up, forward)."""
    dxz = np.array([d[0], d[2]])
    return np.array([dxz @ right_vec(yaw_deg), d[1], dxz @ forward_vec(yaw_deg)])


def sample_grid(cell_at: CellFn, pos: np.ndarray, yaw_deg: float) -> np.ndarray:
    """5x5x5 grid [lat, vert, fwd] in the agent frame, player at the middle of
    the back face. Cell centres are rotated by yaw and looked up in the world,
    so 45 degree headings work."""
    fwd, right = forward_vec(yaw_deg), right_vec(yaw_deg)
    feet_row = math.floor(pos[1] + 1e-6)
    grid = np.zeros(GRID_SHAPE, dtype=np.float32)
    for li in range(GRID_LAT):
        lat = li - GRID_LAT // 2
        for fi in range(GRID_FWD):
            px = pos[0] + fi * fwd[0] + lat * right[0]
            pz = pos[2] + fi * fwd[1] + lat * right[1]
            for vi in range(GRID_VERT):
                py = feet_row + (vi - 2) + 0.5
                grid[li, vi, fi] = cell_at(px, py, pz)
    return grid


def subblock(pos: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Position inside the current block relative to its centre, as
    (forward, lateral), each roughly in [-0.7, 0.7]. Near +0.5 forward means
    standing at the front edge, which is when to jump."""
    frac = np.array([pos[0] - math.floor(pos[0]) - 0.5, pos[2] - math.floor(pos[2]) - 0.5])
    return np.array([frac @ forward_vec(yaw_deg), frac @ right_vec(yaw_deg)])


def build_obs(
    pos,
    vel,
    yaw: float,
    on_ground: bool,
    sprinting: bool,
    next_target,
    goal_target,
    prev_action: int | None,
    cell_at: CellFn,
) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[OBS_SLICES["grid"]] = sample_grid(cell_at, pos, yaw).ravel()
    obs[OBS_SLICES["checkpoint"]] = to_agent_frame(np.asarray(next_target) - pos, yaw) / POS_SCALE
    obs[OBS_SLICES["goal"]] = to_agent_frame(np.asarray(goal_target) - pos, yaw) / POS_SCALE
    obs[OBS_SLICES["vel"]] = to_agent_frame(np.asarray(vel, dtype=np.float64), yaw) * VEL_SCALE
    obs[OBS_SLICES["flags"]] = [float(on_ground), float(sprinting)]
    obs[OBS_SLICES["subblock"]] = subblock(pos, yaw)
    if prev_action is not None:
        obs[OBS_SLICES["prev_action"].start + int(prev_action)] = 1.0
    return obs


def grid_view(obs: np.ndarray) -> np.ndarray:
    """Recover the [lat, vert, fwd] grid from an observation vector."""
    return np.asarray(obs[OBS_SLICES["grid"]]).reshape(GRID_SHAPE)


assert OBS_SLICES["prev_action"].stop - OBS_SLICES["prev_action"].start == NUM_ACTIONS
