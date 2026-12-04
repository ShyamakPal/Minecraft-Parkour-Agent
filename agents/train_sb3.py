"""Train SB3 PPO or DQN from a YAML config (owner: Jack for PPO, Matthew for DQN).

    python -m agents.train_sb3 --config configs/ppo.yaml --seed 0
    python -m agents.train_sb3 --config configs/ppo.yaml --backend minecraft --seed 0
    python -m agents.train_sb3 --config configs/ppo.yaml --set total_timesteps=200000

Writes to runs/<algo>_<backend>_seed<seed>/:
    model.zip          final policy
    vecnormalize.pkl   observation stats (needed to evaluate a PPO model)
    progress.csv       SB3 logs (rollout/ep_rew_mean, rollout/success_rate, ...)
    checkpoints/       every `checkpoint_every` env steps
    config.yaml        exact config used
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import yaml
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecEnvWrapper, VecNormalize

from parkour_env.make_env import make_vec_env

ALGOS = {"ppo": PPO, "dqn": DQN}


class ScaleReward(VecEnvWrapper):
    def __init__(self, venv, scale: float) -> None:
        super().__init__(venv)
        self.scale = scale

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rew, done, info = self.venv.step_wait()
        return obs, rew * self.scale, done, info


def _linear(v: float):
    return lambda progress_remaining: progress_remaining * v


def _parse_value(s: str):
    return yaml.safe_load(s)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--backend", choices=["mock", "minecraft"], default="mock")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--set", nargs="*", default=[], help="override top-level keys, e.g. total_timesteps=200000")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = _parse_value(v)

    algo = cfg["algo"]
    run = args.run_name or f"{algo}_{args.backend}_seed{args.seed}"
    out = os.path.join("runs", run)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump({**cfg, "backend": args.backend, "seed": args.seed}, f)

    venv = make_vec_env(args.backend, cfg["courses"], n_envs=cfg["n_envs"], seed=args.seed)
    if cfg.get("reward_scale", 1.0) != 1.0:
        venv = ScaleReward(venv, cfg["reward_scale"])
    if cfg.get("vec_normalize"):
        venv = VecNormalize(venv, gamma=cfg["params"].get("gamma", 0.99), **cfg["vec_normalize"])

    params = dict(cfg["params"])
    lr = params.get("learning_rate")
    if isinstance(lr, dict) and "linear" in lr:
        params["learning_rate"] = _linear(float(lr["linear"]))

    model = ALGOS[algo]("MlpPolicy", venv, seed=args.seed, device="cpu", verbose=0, **params)
    model.set_logger(configure(out, ["stdout", "csv", "tensorboard"]))

    save_freq = max(1, cfg.get("checkpoint_every", 50_000) // cfg["n_envs"])
    ckpt = CheckpointCallback(
        save_freq=save_freq,
        save_path=os.path.join(out, "checkpoints"),
        save_vecnormalize=bool(cfg.get("vec_normalize")),
    )
    model.learn(total_timesteps=int(cfg["total_timesteps"]), callback=ckpt, progress_bar=False)

    model.save(os.path.join(out, "model.zip"))
    if isinstance(venv, VecNormalize):
        venv.save(os.path.join(out, "vecnormalize.pkl"))
    print(f"saved {out}/model.zip")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
