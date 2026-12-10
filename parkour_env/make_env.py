"""One entry point for every script: make_vec_env(backend, courses, n_envs, seed).

backend="mock"       N MockParkourEnv in an SB3 DummyVecEnv
backend="minecraft"  ParkourVecEnv (N Mineflayer bots, parkour_env/vec_env.py).
                     Needs the Paper server and `node bot_server/index.js --bots >=n_envs`.
Both are wrapped in VecMonitor, so SB3 logs return/length/success.
"""

from __future__ import annotations

from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor


# logged per episode (monitor.csv) alongside SB3's r (return), l (length), t (seconds)
EPISODE_KEYS = ("is_success", "course", "event", "fail_reason")


def make_vec_env(
    backend: str = "mock",
    courses: list[str] | None = None,
    n_envs: int = 8,
    seed: int = 0,
    monitor_path: str | None = None,
) -> VecEnv:
    """monitor_path: if given, every finished episode is appended to this CSV."""
    if backend == "mock":
        from .mock_env import MockParkourEnv

        venv = DummyVecEnv([lambda: MockParkourEnv(courses=courses) for _ in range(n_envs)])
        venv.seed(seed)
    elif backend == "minecraft":
        from .vec_env import ParkourVecEnv

        venv = ParkourVecEnv(courses=courses, n_envs=n_envs, seed=seed)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    return VecMonitor(venv, filename=monitor_path, info_keywords=EPISODE_KEYS)
