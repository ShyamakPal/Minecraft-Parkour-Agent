"""One entry point for every script: make_vec_env(backend, courses, n_envs, seed).

backend="mock"       N MockParkourEnv in an SB3 DummyVecEnv (each wrapped in
                     Monitor, so SB3 logs episode return/length/success)
backend="minecraft"  ParkourVecEnv (N Mineflayer bots, parkour_env/vec_env.py)
                     in a VecMonitor. Needs the Paper server and
                     `node bot_server/index.js --bots >=n_envs` running.
"""

from __future__ import annotations

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor


def make_vec_env(backend: str = "mock", courses: list[str] | None = None, n_envs: int = 8, seed: int = 0) -> VecEnv:
    if backend == "mock":
        from .mock_env import MockParkourEnv

        def factory(i):
            def _f():
                return Monitor(MockParkourEnv(courses=courses), info_keywords=("is_success", "course"))

            return _f

        venv = DummyVecEnv([factory(i) for i in range(n_envs)])
        venv.seed(seed)
        return venv
    if backend == "minecraft":
        from .vec_env import ParkourVecEnv

        return VecMonitor(ParkourVecEnv(courses=courses, n_envs=n_envs, seed=seed), info_keywords=("is_success", "course"))
    raise ValueError(f"unknown backend {backend!r}")
