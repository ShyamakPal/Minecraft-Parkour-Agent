"""ParkourVecEnv: SB3 VecEnv over N Mineflayer bots in real Minecraft.

    venv = ParkourVecEnv(courses=["train_1"], n_envs=16, seed=0)

Needs the Paper server (RCON on) and `node bot_server/index.js --bots >=N`.
make_env.make_vec_env("minecraft", ...) wraps it in VecMonitor, so training
and eval scripts work unchanged.

Per step: Python turns each action into keys + an absolute yaw, the bot server
holds them for TICKS_PER_ACTION ticks on every bot at once and returns each
tick's state. Everything after that (goal/fail checks, reward, observation)
runs here in course-local coordinates with the same code as the mock env.
Block lookups for the 5x5x5 grid come from the course JSON (the atlas is built
from it and courses never change during training), so the server only has to
report position, velocity and onGround.

Python's yaw is authoritative: it is sent every step, so it never drifts.
"""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from .atlas import CourseAtlas
from .bot_client import BotClient
from .courses import TRAIN_COURSES, Course, load_course
from .events import course_outcome
from .mc_config import MCConfig
from .obs import build_obs
from .rcon import Rcon, bot_respawn_commands, bot_setup_commands, world_setup_commands
from .reward import PathReward
from .spec import ACTION_KEYS, MAX_STEPS, NUM_ACTIONS, OBS_DIM, TURN_DEGREES, Action


class ParkourVecEnv(VecEnv):
    def __init__(
        self,
        courses: list[str] | None = None,
        n_envs: int = 8,
        seed: int = 0,
        *,
        config: MCConfig | None = None,
        client=None,
        rcon=None,
        build: bool = True,
        copies: int | None = None,
        start_noise: float = 0.2,
        max_steps: int = MAX_STEPS,
        verbose: bool = True,
    ) -> None:
        self.course_names = list(courses or TRAIN_COURSES)
        self.courses: dict[str, Course] = {n: load_course(n) for n in self.course_names}
        self.max_steps = max_steps
        self.start_noise = start_noise
        self.render_mode = None
        super().__init__(
            n_envs,
            gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32),
            gym.spaces.Discrete(NUM_ACTIONS),
        )

        cfg = config if config is not None else (MCConfig.from_env() if client is None or rcon is None else MCConfig())
        self.client = client if client is not None else BotClient(cfg.ws_url)
        self.bot_names = self.client.wait_ready(n_envs)
        self.rcon = rcon if rcon is not None else Rcon(cfg.rcon_host, cfg.rcon_port, cfg.rcon_password)

        self.atlas = CourseAtlas(self.courses, copies or n_envs, origin=cfg.atlas_origin)
        t0 = time.time()
        if build:
            self.rcon.run(world_setup_commands(cfg.freeze_ticks))
            self.rcon.run(self.atlas.build_commands())
        self.rcon.run(bot_setup_commands(self.bot_names))
        if verbose:
            print(f"[ParkourVecEnv] {n_envs} bots, {len(self.atlas.slots)} course copies "
                  f"({'built' if build else 'reused'} in {time.time() - t0:.1f}s)")

        n = n_envs
        self._rngs = [np.random.default_rng(seed + i) for i in range(n)]
        self._slot = [None] * n
        self._course: list[Course | None] = [None] * n
        self._pos = np.zeros((n, 3))
        self._vel = np.zeros((n, 3))
        self._yaw = np.zeros(n)
        self._on_ground = np.zeros(n, dtype=bool)
        self._sprinting = np.zeros(n, dtype=bool)
        self._prev_action: list[int | None] = [None] * n
        self._steps = np.zeros(n, dtype=int)
        self._reward: list[PathReward | None] = [None] * n
        self._spawns: list[int | None] = [None] * n
        self._actions = None

    # ------------------------------------------------------------- VecEnv
    def reset(self) -> np.ndarray:
        self._reset_envs(list(range(self.num_envs)))
        self._reset_seeds()
        self._reset_options()
        return np.stack([self._obs(i) for i in range(self.num_envs)])

    def step_async(self, actions) -> None:
        self._actions = np.asarray(actions).reshape(-1)

    def step_wait(self):
        n = self.num_envs
        cmds = []
        for i in range(n):
            a = Action(int(self._actions[i]))
            if a == Action.TURN_LEFT:
                self._yaw[i] = (self._yaw[i] - TURN_DEGREES) % 360
            elif a == Action.TURN_RIGHT:
                self._yaw[i] = (self._yaw[i] + TURN_DEGREES) % 360
            fwd, sprint, jump = ACTION_KEYS[a]
            self._sprinting[i] = sprint and fwd
            cmds.append({"id": i, "forward": fwd, "sprint": sprint, "jump": jump, "yaw": float(self._yaw[i])})
        ticks = self.client.step(cmds)

        obs = np.zeros((n, OBS_DIM), dtype=np.float32)
        rewards = np.zeros(n, dtype=np.float32)
        dones = np.zeros(n, dtype=bool)
        infos: list[dict] = []
        to_reset = []
        for i in range(n):
            event, reason = "none", "none"
            for s in ticks[i]:
                if not s.get("alive", True):
                    # died, stalled or disconnected: keep the last good position
                    event, reason = "fail", "stalled" if s.get("stalled") else "dead"
                    break
                self._absorb(i, s)
                event, reason = course_outcome(self._course[i], self._pos[i], self._on_ground[i])
                if event != "none":
                    break
            self._steps[i] += 1
            self._prev_action[i] = int(self._actions[i])
            terminated = event in ("goal", "fail")
            truncated = not terminated and self._steps[i] >= self.max_steps
            if truncated:
                event = "timeout"
            rewards[i] = self._reward[i].step(self._pos[i], event)
            obs[i] = self._obs(i)
            info = {"event": event, "course": self._course[i].name, "steps": int(self._steps[i])}
            if terminated or truncated:
                info["is_success"] = event == "goal"
                info["fail_reason"] = reason if event == "fail" else "none"
                info["terminal_observation"] = obs[i].copy()
                info["TimeLimit.truncated"] = bool(truncated)
                dones[i] = True
                to_reset.append(i)
            infos.append(info)

        if to_reset:
            self._reset_envs(to_reset)
            for i in to_reset:
                obs[i] = self._obs(i)
        return obs, rewards, dones, infos

    def close(self) -> None:
        self.client.close()
        self.rcon.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._indices(indices))

    def set_attr(self, attr_name, value, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("ParkourVecEnv has no per-env sub-environments")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._indices(indices))

    def _indices(self, indices):
        if indices is None:
            return range(self.num_envs)
        if isinstance(indices, int):
            return [indices]
        return indices

    # ------------------------------------------------------------ helpers
    def _reset_envs(self, idxs: list[int]) -> None:
        items = []
        for i in idxs:
            if self._seeds[i] is not None:
                self._rngs[i] = np.random.default_rng(self._seeds[i])
            rng = self._rngs[i]
            if self._slot[i] is not None:
                self.atlas.release(self._slot[i])
            name = (self._options[i] or {}).get("course")
            if name is None:
                name = self.course_names[int(rng.integers(len(self.course_names)))]
            course = self.courses[name]
            slot = self.atlas.acquire(name, rng, preferred_copy=i)
            self._slot[i], self._course[i] = slot, course
            start = course.start.copy()
            if self.start_noise > 0:
                start[[0, 2]] += rng.uniform(-self.start_noise, self.start_noise, 2)
            self._yaw[i] = course.start_yaw % 360
            items.append({"id": i, "pos": (self.atlas.slots[slot].origin + start).tolist(), "yaw": float(self._yaw[i]),
                          "box": self.atlas.chunk_box(slot)})

        states = self.client.reset(items)
        for i, s in zip(idxs, states):
            if not s.get("alive", True) or s.get("pos") is None:
                raise RuntimeError(f"bot {self.bot_names[i]} is not in the world after reset: {s}")
            if self._spawns[i] is not None and s.get("spawns") != self._spawns[i]:
                self.rcon.run(bot_respawn_commands(self.bot_names[i]), check=False)  # died or rejoined
            self._spawns[i] = s.get("spawns")
            self._absorb(i, s)
            self._sprinting[i] = False
            self._prev_action[i] = None
            self._steps[i] = 0
            self._reward[i] = PathReward(self._course[i].path_targets())
            self._reward[i].reset(self._pos[i])
            self.reset_infos[i] = {"event": "none", "course": self._course[i].name, "steps": 0}

    def _absorb(self, i: int, s: dict) -> None:
        self._pos[i] = np.asarray(s["pos"], dtype=np.float64) - self.atlas.slots[self._slot[i]].origin
        self._vel[i] = s["vel"]
        self._on_ground[i] = bool(s["on_ground"])

    def _obs(self, i: int) -> np.ndarray:
        c = self._course[i]
        return build_obs(
            self._pos[i],
            self._vel[i],
            self._yaw[i],
            self._on_ground[i],
            self._sprinting[i],
            self._reward[i].next_target,
            c.path_targets()[-1],
            self._prev_action[i],
            c.cell_at,
        )
