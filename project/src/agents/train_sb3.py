"""Train SB3 PPO or DQN from a YAML config (owner: Jack for PPO, Matthew for DQN).

    python -m agents.train_sb3 --config configs/ppo.yaml --seed 0
    python -m agents.train_sb3 --config configs/ppo.yaml --backend minecraft --seed 0
    python -m agents.train_sb3 --config configs/ppo.yaml --set total_timesteps=200000

Writes to runs/<algo>_<backend>_seed<seed>/:
    model.zip          final policy (also saved if training crashes or is stopped)
    vecnormalize.pkl   observation stats (needed to evaluate a PPO model)
    progress.csv       SB3 logs every update (100-episode rolling success / return / length, losses, fps)
    monitor.csv        one row per episode: r (return), l (steps), t (seconds), is_success,
                       course, event (goal/fail/timeout), fail_reason (lava/fall/dead/stalled)
    checkpoints/       model (+ vecnormalize) every `checkpoint_every` env steps
    config.yaml        exact config used
    run_info.json      status (completed/crashed/interrupted), wall time, fps, git commit, versions

If a run crashes:  python -m agents.train_sb3 --config ... --backend minecraft --run-name <same> --resume runs/<same>
continues from the newest checkpoint and logs the rest into runs/<same>/resume1/.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime

import numpy as np
import stable_baselines3 as sb3
import torch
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


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _latest_checkpoint(path: str) -> str:
    """A checkpoint .zip, or a run dir -> its newest checkpoints/rl_model_<N>_steps.zip."""
    if path.endswith(".zip"):
        return path
    ckpts = glob.glob(os.path.join(path, "checkpoints", "rl_model_*_steps.zip"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {path}/checkpoints")
    return max(ckpts, key=lambda c: int(re.search(r"_(\d+)_steps", c).group(1)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--backend", choices=["mock", "minecraft"], default="mock")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", default=None,
                   help="continue a crashed run: its run dir (newest checkpoint) or a checkpoint .zip")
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

    # A resumed run logs into out/resume<k>/ so nothing from the first part is overwritten.
    log_dir, ckpt = out, None
    if args.resume:
        ckpt = _latest_checkpoint(args.resume)
        k = 1
        while os.path.exists(os.path.join(out, f"resume{k}")):
            k += 1
        log_dir = os.path.join(out, f"resume{k}")
        os.makedirs(log_dir)
    elif os.path.exists(os.path.join(out, "model.zip")):
        raise SystemExit(f"{out} already has a trained model; pick another --run-name or use --resume")

    with open(os.path.join(log_dir, "config.yaml"), "w") as f:
        yaml.safe_dump({**cfg, "backend": args.backend, "seed": args.seed, "resumed_from": ckpt}, f)

    info = {
        "run": run, "algo": algo, "backend": args.backend, "seed": args.seed, "config": args.config,
        "courses": cfg["courses"], "n_envs": cfg["n_envs"], "total_timesteps_target": int(cfg["total_timesteps"]),
        "resumed_from": ckpt, "git_commit": _git_commit(), "status": "running",
        "started": datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "stable_baselines3": sb3.__version__, "torch": torch.__version__},
    }
    info_path = os.path.join(log_dir, "run_info.json")

    def write_info():
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)

    write_info()

    venv = make_vec_env(args.backend, cfg["courses"], n_envs=cfg["n_envs"], seed=args.seed,
                        monitor_path=os.path.join(log_dir, "monitor.csv"))
    if cfg.get("reward_scale", 1.0) != 1.0:
        venv = ScaleReward(venv, cfg["reward_scale"])

    if ckpt:
        vn_ckpt = ckpt.replace("rl_model_", "rl_model_vecnormalize_").replace(".zip", ".pkl")
        if cfg.get("vec_normalize"):
            venv = VecNormalize.load(vn_ckpt, venv)
            venv.training = True
        model = ALGOS[algo].load(ckpt, env=venv, device="cpu")
        print(f"resuming from {ckpt} at {model.num_timesteps} steps")
    else:
        if cfg.get("vec_normalize"):
            venv = VecNormalize(venv, gamma=cfg["params"].get("gamma", 0.99), **cfg["vec_normalize"])
        params = dict(cfg["params"])
        lr = params.get("learning_rate")
        if isinstance(lr, dict) and "linear" in lr:
            params["learning_rate"] = _linear(float(lr["linear"]))
        model = ALGOS[algo]("MlpPolicy", venv, seed=args.seed, device="cpu", verbose=0, **params)
    model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    save_freq = max(1, cfg.get("checkpoint_every", 50_000) // cfg["n_envs"])
    ckpt_cb = CheckpointCallback(
        save_freq=save_freq,
        save_path=os.path.join(out, "checkpoints"),
        save_vecnormalize=bool(cfg.get("vec_normalize")),
    )

    t0 = time.time()
    steps0 = model.num_timesteps
    try:
        model.learn(total_timesteps=int(cfg["total_timesteps"]) - steps0, callback=ckpt_cb,
                    progress_bar=False, reset_num_timesteps=not ckpt)
        info["status"] = "completed"
    except BaseException as e:  # noqa: BLE001  (Ctrl-C, bot server crash, ...): still save the model
        info["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "crashed"
        info["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        # Always leave a usable model behind, even after a crash.
        model.save(os.path.join(out, "model.zip"))
        if isinstance(venv, VecNormalize):
            venv.save(os.path.join(out, "vecnormalize.pkl"))
        wall = time.time() - t0
        info.update(
            finished=datetime.now().isoformat(timespec="seconds"),
            wall_seconds=round(wall, 1),
            num_timesteps=int(model.num_timesteps),
            mean_fps=round((model.num_timesteps - steps0) / max(wall, 1e-9), 1),
        )
        write_info()
        print(f"saved {out}/model.zip ({info['status']}, {model.num_timesteps} steps, {wall / 60:.1f} min)")
        try:
            venv.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
