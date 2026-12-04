"""MockParkourEnv: fast pure-Python stand-in for the Paper + Mineflayer backend.

It uses the same course JSON, obs.py, reward.py and action set as the real env,
with movement physics close to vanilla/prismarine-physics (jump 0.42, gravity
0.08, drag 0.98, ground friction 0.546, sprint-jump boost 0.2, landing on a
0.6-wide footprint). Collisions are simplified, so it is a development tool:
use it to debug agents, baselines and eval while the bot server is being built,
and for quick hyperparameter checks. Results in the report come from Minecraft.

It is a plain gymnasium.Env; make_env.make_vec_env() wraps N of them in an SB3
DummyVecEnv so the training code is identical for both backends.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from .courses import Course, TRAIN_COURSES, load_course
from .obs import build_obs, forward_vec
from .reward import PathReward
from .spec import (
    ACTION_KEYS,
    CELL_GOAL,
    CELL_HAZARD,
    CELL_SOLID,
    MAX_STEPS,
    NUM_ACTIONS,
    OBS_DIM,
    TICKS_PER_ACTION,
    TURN_DEGREES,
    Action,
)

JUMP_VELOCITY = 0.42
GRAVITY = 0.08
AIR_DRAG = 0.98
GROUND_FRICTION = 0.546
AIR_FRICTION = 0.91
WALK_ACCEL_GROUND = 0.098
SPRINT_ACCEL_GROUND = 0.1274
WALK_ACCEL_AIR = 0.02
SPRINT_ACCEL_AIR = 0.026
SPRINT_JUMP_BOOST = 0.2
HALF_WIDTH = 0.3
HEIGHT = 1.8


class MockParkourEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        courses: list[str] | None = None,
        max_steps: int = MAX_STEPS,
        start_noise: float = 0.2,
    ) -> None:
        self.course_names = list(courses or TRAIN_COURSES)
        self._courses: dict[str, Course] = {n: load_course(n) for n in self.course_names}
        self.max_steps = max_steps
        self.start_noise = start_noise
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        name = (options or {}).get("course")
        if name is None:
            name = self.course_names[self.np_random.integers(len(self.course_names))]
        if name not in self._courses:
            self._courses[name] = load_course(name)
        self.course = self._courses[name]
        self.pos = self.course.start.copy()
        if self.start_noise > 0:
            self.pos[[0, 2]] += self.np_random.uniform(-self.start_noise, self.start_noise, 2)
        self.vel = np.zeros(3)
        self.yaw = self.course.start_yaw
        self.on_ground = True
        self.sprinting = False
        self.prev_action: int | None = None
        self.steps = 0
        self.reward_fn = PathReward(self.course.path_targets())
        self.reward_fn.reset(self.pos)
        return self._obs(), self._info("none")

    def step(self, action):
        action = Action(int(action))
        if action == Action.TURN_LEFT:
            self.yaw = (self.yaw - TURN_DEGREES) % 360
        elif action == Action.TURN_RIGHT:
            self.yaw = (self.yaw + TURN_DEGREES) % 360
        fwd, sprint, jump = ACTION_KEYS[action]
        self.sprinting = sprint and fwd

        event = "none"
        for t in range(TICKS_PER_ACTION):
            self._tick(fwd, sprint, jump and t == 0)
            event = self._event()
            if event != "none":
                break
        self.steps += 1
        self.prev_action = int(action)

        terminated = event in ("goal", "fail")
        truncated = not terminated and self.steps >= self.max_steps
        if truncated:
            event = "timeout"
        reward = self.reward_fn.step(self.pos, event)
        return self._obs(), reward, terminated, truncated, self._info(event)

    # -------------------------------------------------------------- physics
    def _solid(self, x: float, y: float, z: float) -> bool:
        return self.course.cell_at(x, y, z) in (CELL_SOLID, CELL_GOAL)

    def _footprint_solid(self, x: float, y: float, z: float) -> bool:
        h = HALF_WIDTH - 1e-3
        return any(self._solid(x + dx, y, z + dz) for dx in (-h, h) for dz in (-h, h))

    def _tick(self, forward: bool, sprint: bool, jump: bool) -> None:
        f = forward_vec(self.yaw)
        if jump and self.on_ground:
            self.vel[1] = JUMP_VELOCITY
            if sprint and forward:
                self.vel[0] += SPRINT_JUMP_BOOST * f[0]
                self.vel[2] += SPRINT_JUMP_BOOST * f[1]
            self.on_ground = False

        if self.on_ground:
            friction = GROUND_FRICTION
            accel = SPRINT_ACCEL_GROUND if sprint else WALK_ACCEL_GROUND
        else:
            friction = AIR_FRICTION
            accel = SPRINT_ACCEL_AIR if sprint else WALK_ACCEL_AIR
        if not forward:
            accel = 0.0
        self.vel[0] = self.vel[0] * friction + accel * f[0]
        self.vel[2] = self.vel[2] * friction + accel * f[1]

        y = self.pos[1]
        for axis in (0, 2):  # walls at feet or head height stop that axis
            new = self.pos.copy()
            new[axis] += self.vel[axis]
            if self._solid(new[0], y, new[2]) or self._solid(new[0], y + 1, new[2]):
                self.vel[axis] = 0.0
            else:
                self.pos = new
        x, _, z = self.pos

        new_y = y + self.vel[1]
        self.on_ground = False
        if self.vel[1] <= 0 and math.floor(new_y) < math.floor(y + 1e-9):
            row = math.floor(new_y)
            if self._footprint_solid(x, row, z):
                new_y = row + 1.0
                self.vel[1] = 0.0
                self.on_ground = True
        elif self.vel[1] > 0 and self._footprint_solid(x, new_y + HEIGHT, z):
            new_y = y
            self.vel[1] = 0.0
        if not self.on_ground and self.vel[1] == 0.0 and new_y == y:
            self.on_ground = self._footprint_solid(x, y - 1, z)
        self.pos[1] = new_y
        if not self.on_ground:
            self.vel[1] = (self.vel[1] - GRAVITY) * AIR_DRAG

    def _event(self) -> str:
        x, y, z = self.pos
        c = self.course
        if c.cell_at(x, y, z) == CELL_HAZARD or (self.on_ground and c.cell_at(x, y - 1, z) == CELL_HAZARD):
            return "fail"
        if y < c.fail_y:
            return "fail"
        gx, gy, gz = c.goal
        if (
            self.on_ground
            and math.floor(y - 1 + 1e-6) == gy
            and abs(x - (gx + 0.5)) <= 0.5 + HALF_WIDTH
            and abs(z - (gz + 0.5)) <= 0.5 + HALF_WIDTH
        ):
            return "goal"
        return "none"

    # ------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        return build_obs(
            self.pos,
            self.vel,
            self.yaw,
            self.on_ground,
            self.sprinting,
            self.reward_fn.next_target,
            self.course.path_targets()[-1],
            self.prev_action,
            self.course.cell_at,
        )

    def _info(self, event: str) -> dict:
        info = {"event": event, "course": self.course.name, "steps": self.steps}
        if event != "none":
            info["is_success"] = event == "goal"
        return info
