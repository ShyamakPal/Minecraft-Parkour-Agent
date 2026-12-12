"""Evaluation (owner: Jack). Runs any SB3-style policy (anything with
predict(obs, deterministic=...)) on one course through a VecEnv and returns
success rate, mean discounted return, and mean steps to goal.

Each of the N parallel envs runs the same number of episodes, so short episodes
(quick failures) aren't over-counted, which would happen if we stopped at the
first 100 finished episodes.
"""

from __future__ import annotations

import numpy as np

from parkour_env.make_env import make_vec_env
from parkour_env.spec import GAMMA


def evaluate_course(
    policy,
    course: str,
    episodes: int = 100,
    backend: str = "mock",
    n_envs: int = 10,
    seed: int = 10_000,
    deterministic: bool = True,
    vec_normalize_path: str | None = None,
    episode_log: list | None = None,
) -> dict:
    """Returns the summary row. If episode_log is a list, one dict per episode is appended to it."""
    n_envs = min(n_envs, episodes)
    per_env = int(np.ceil(episodes / n_envs))
    venv = make_vec_env(backend, [course], n_envs=n_envs, seed=seed)
    if vec_normalize_path:
        from stable_baselines3.common.vec_env import VecNormalize

        venv = VecNormalize.load(vec_normalize_path, venv)
        venv.training = False
        venv.norm_reward = False

    obs = venv.reset()
    done_count = np.zeros(n_envs, dtype=int)
    disc_ret = np.zeros(n_envs)
    ret = np.zeros(n_envs)
    discount = np.ones(n_envs)
    results = []
    while (done_count < per_env).any():
        actions, _ = policy.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = venv.step(actions)
        raw_rewards = venv.get_original_reward() if vec_normalize_path else rewards
        disc_ret += discount * raw_rewards
        ret += raw_rewards
        discount *= GAMMA
        for i in np.flatnonzero(dones):
            if done_count[i] < per_env:
                info = infos[i]
                results.append(
                    {
                        "success": bool(info.get("is_success", info.get("event") == "goal")),
                        "event": info.get("event"),
                        "fail_reason": info.get("fail_reason", "none"),
                        "steps": int(info.get("steps", info.get("episode", {}).get("l", 0))),
                        "return": float(ret[i]),
                        "discounted_return": float(disc_ret[i]),
                    }
                )
            done_count[i] += 1
            disc_ret[i] = 0.0
            ret[i] = 0.0
            discount[i] = 1.0
    venv.close()

    results = results[:episodes]
    if episode_log is not None:
        episode_log.extend({"course": course, "episode": k, **r} for k, r in enumerate(results))
    wins = [r for r in results if r["success"]]
    n = len(results)
    rate = len(wins) / n
    return {
        "course": course,
        "episodes": n,
        "success_rate": rate,
        "success_rate_se": float(np.sqrt(rate * (1 - rate) / n)),  # binomial standard error
        "mean_discounted_return": float(np.mean([r["discounted_return"] for r in results])),
        "std_discounted_return": float(np.std([r["discounted_return"] for r in results])),
        "mean_return": float(np.mean([r["return"] for r in results])),
        "mean_steps_to_goal": float(np.mean([r["steps"] for r in wins])) if wins else float("nan"),
        "std_steps_to_goal": float(np.std([r["steps"] for r in wins])) if wins else float("nan"),
        "mean_episode_length": float(np.mean([r["steps"] for r in results])),
        "fail_rate": float(np.mean([r["event"] == "fail" for r in results])),
        "fail_lava_rate": float(np.mean([r["fail_reason"] == "lava" for r in results])),
        "fail_fall_rate": float(np.mean([r["fail_reason"] == "fall" for r in results])),
        "fail_other_rate": float(np.mean([r["fail_reason"] in ("dead", "stalled") for r in results])),
        "timeout_rate": float(np.mean([r["event"] == "timeout" for r in results])),
    }
