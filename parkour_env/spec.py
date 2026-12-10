"""The locked observation / action / reward spec from PLAN.md section 2.

Everything (obs.py, reward.py, the real ParkourVecEnv, the mock env, agents,
baselines) imports from here, so a change to the spec happens in one place.

Yaw convention used everywhere in Python: degrees, vanilla Minecraft style
(0 = facing +z / south, 90 = facing -x / west, turning right increases yaw).
Forward vector = (-sin(yaw), 0, cos(yaw)). If the bot server reports yaw in
another convention (Mineflayer uses radians with its own zero), convert it in
the VecEnv before calling obs.py. Easy check: hold forward for a few ticks and
confirm the position moves along forward_vec(yaw).
"""

from __future__ import annotations

from enum import IntEnum


# ---------------------------------------------------------------------------
# Actions: Discrete(7), each held for TICKS_PER_ACTION game ticks.
# (JUMP_IN_PLACE was dropped 2026-12-09: forward-jump and sprint-jump cover it.)
# ---------------------------------------------------------------------------
class Action(IntEnum):
    NOOP = 0
    FORWARD = 1
    SPRINT = 2
    FORWARD_JUMP = 3
    SPRINT_JUMP = 4
    TURN_LEFT = 5
    TURN_RIGHT = 6


NUM_ACTIONS = len(Action)
ACTION_NAMES = [a.name.lower() for a in Action]

# action -> (forward, sprint, jump); turns are handled separately
ACTION_KEYS = {
    Action.NOOP: (False, False, False),
    Action.FORWARD: (True, False, False),
    Action.SPRINT: (True, True, False),
    Action.FORWARD_JUMP: (True, False, True),
    Action.SPRINT_JUMP: (True, True, True),
    Action.TURN_LEFT: (False, False, False),
    Action.TURN_RIGHT: (False, False, False),
}

TURN_DEGREES = 45
TICKS_PER_ACTION = 2
MAX_STEPS = 300  # timeout -> truncated, not terminated

# ---------------------------------------------------------------------------
# Grid: 5x5x5, player at the middle of the back face, agent frame
# ---------------------------------------------------------------------------
GRID_LAT = 5   # index 0..4 -> -2..+2 blocks, positive = agent's right
GRID_VERT = 5  # index 0..4 -> feet-2, under feet, feet, head, above head
GRID_FWD = 5   # index 0..4 -> 0..+4 blocks ahead (0 = own column)
GRID_SHAPE = (GRID_LAT, GRID_VERT, GRID_FWD)

# scalar coding from the plan
CELL_AIR = 0.0
CELL_SOLID = 1.0
CELL_HAZARD = -1.0
CELL_GOAL = 2.0

# vertical indices worth naming
V_UNDER_FEET = 1
V_FEET = 2
V_HEAD = 3
LAT_CENTER = 2

# ---------------------------------------------------------------------------
# Observation layout (145 floats)
# ---------------------------------------------------------------------------
_sizes = [
    ("grid", 125),
    ("checkpoint", 3),  # next checkpoint, agent frame (right, up, fwd) / 10
    ("goal", 3),        # goal, agent frame / 10
    ("vel", 3),         # velocity, agent frame (blocks/tick) * VEL_SCALE
    ("flags", 2),       # on_ground, sprinting
    ("subblock", 2),    # position inside the current block: fwd, lateral
    ("prev_action", NUM_ACTIONS),
]
OBS_SLICES: dict[str, slice] = {}
_i = 0
for _name, _n in _sizes:
    OBS_SLICES[_name] = slice(_i, _i + _n)
    _i += _n
OBS_DIM = _i

POS_SCALE = 10.0
VEL_SCALE = 3.0

# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------
GAMMA = 0.99
REWARD_GOAL = 100.0
REWARD_FAIL = -50.0
REWARD_STEP = -0.1
CHECKPOINT_RADIUS = 1.0  # horizontal distance at which a checkpoint counts as reached
