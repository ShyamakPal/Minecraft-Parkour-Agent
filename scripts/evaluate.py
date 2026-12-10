"""Evaluate agents on the train and unseen test courses (owner: Jack).

    python -m scripts.evaluate --backend minecraft --agents random rule_based \
        ppo=runs/ppo_minecraft_seed0 dqn=runs/dqn_minecraft_seed0

Agent specs:
    random, rule_based          baselines
    ppo=<run dir>               <run dir>/model.zip (+ vecnormalize.pkl if present)
    ppo=<run dir>@200000        the checkpoint saved at 200000 steps
    ppo_fixed=<run dir>         any label; the algorithm is the part before the first "_"
Several runs with the same label are seeds of one algorithm; plot.py averages them.

Writes (rows are appended as each course finishes, so a crash keeps what is done):
    <out-dir>/eval.csv           one row per (agent, run, checkpoint, course): success rate,
                                 discounted / plain return, steps to goal, fail breakdown, ...
    <out-dir>/eval_episodes.csv  one row per episode
Use --append to add to existing files instead of starting them over.

Checkpoint curve (generalization vs training steps), for each run:
    python -m scripts.evaluate --backend minecraft --checkpoints runs/ppo_minecraft_seed0 \
        --every 100000 --episodes 30 --out-dir results/checkpoints
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

import yaml

from agents.baselines import RandomAgent, RuleBasedAgent
from agents.evaluation import evaluate_course
from parkour_env.courses import TEST_COURSES, TRAIN_COURSES


def run_algo(run_dir: str) -> str:
    with open(os.path.join(run_dir, "config.yaml")) as f:
        return yaml.safe_load(f)["algo"]


def load(spec: str):
    """Returns (label, run, steps, policy, vecnormalize_path)."""
    if spec == "random":
        return "random", "-", "-", RandomAgent(seed=0), None
    if spec == "rule_based":
        return "rule_based", "-", "-", RuleBasedAgent(), None
    label, target = spec.split("=", 1)
    run_dir, _, steps = target.partition("@")
    algo = label.split("_")[0]
    if algo not in ("ppo", "dqn"):
        algo = run_algo(run_dir)
    from stable_baselines3 import DQN, PPO

    cls = {"ppo": PPO, "dqn": DQN}[algo]
    if steps:
        model_path = os.path.join(run_dir, "checkpoints", f"rl_model_{steps}_steps.zip")
        vn = os.path.join(run_dir, "checkpoints", f"rl_model_vecnormalize_{steps}_steps.pkl")
    else:
        model_path = os.path.join(run_dir, "model.zip")
        vn = os.path.join(run_dir, "vecnormalize.pkl")
    model = cls.load(model_path, device="cpu")
    run = os.path.basename(os.path.normpath(run_dir))
    return label, run, steps or str(model.num_timesteps), model, vn if os.path.exists(vn) else None


def checkpoint_specs(run_dir: str, every: int) -> list[str]:
    """label=run@steps for checkpoints spaced >= every steps apart, plus the final model."""
    algo = run_algo(run_dir)
    found = sorted(
        int(re.search(r"rl_model_(\d+)_steps\.zip", p).group(1))
        for p in glob.glob(os.path.join(run_dir, "checkpoints", "rl_model_*_steps.zip"))
    )
    picked, last = [], -every
    for s in found:
        if s - last >= every:
            picked.append(s)
            last = s
    specs = [f"{algo}={run_dir}@{s}" for s in picked]
    # the final model, unless it is the same as the last checkpoint
    final_steps = None
    info = os.path.join(run_dir, "run_info.json")
    if os.path.exists(info):
        with open(info) as f:
            final_steps = json.load(f).get("num_timesteps")
    if os.path.exists(os.path.join(run_dir, "model.zip")) and final_steps not in found[-1:]:
        specs.append(f"{algo}={run_dir}")
    return specs


class AppendCSV:
    def __init__(self, path: str, append: bool) -> None:
        self.path = path
        self.has_header = append and os.path.exists(path) and os.path.getsize(path) > 0
        if not append and os.path.exists(path):
            os.remove(path)

    def write(self, rows: list[dict]) -> None:
        if not rows:
            return
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if not self.has_header:
                w.writeheader()
                self.has_header = True
            w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agents", nargs="*", default=[])
    p.add_argument("--checkpoints", nargs="*", default=[], help="run dirs: evaluate their checkpoints")
    p.add_argument("--every", type=int, default=100_000, help="checkpoint spacing for --checkpoints")
    p.add_argument("--split", choices=["train", "test", "both"], default="both")
    p.add_argument("--courses", nargs="*", default=None, help="override the course list")
    p.add_argument("--backend", choices=["mock", "minecraft"], default="mock")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--n-envs", type=int, default=10)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--append", action="store_true")
    args = p.parse_args()

    specs = list(args.agents)
    for run_dir in args.checkpoints:
        specs += checkpoint_specs(run_dir, args.every)
    if not specs:
        p.error("give --agents and/or --checkpoints")

    courses = args.courses or (
        (TRAIN_COURSES if args.split in ("train", "both") else [])
        + (TEST_COURSES if args.split in ("test", "both") else [])
    )
    os.makedirs(args.out_dir, exist_ok=True)
    summary = AppendCSV(os.path.join(args.out_dir, "eval.csv"), args.append)
    episodes = AppendCSV(os.path.join(args.out_dir, "eval_episodes.csv"), args.append)

    for spec in specs:
        label, run, steps, policy, vn = load(spec)
        for c in courses:
            split = "train" if c in TRAIN_COURSES else "test"
            ep_log: list[dict] = []
            r = evaluate_course(
                policy, c, episodes=args.episodes, backend=args.backend, n_envs=args.n_envs,
                deterministic=not args.stochastic, vec_normalize_path=vn, episode_log=ep_log,
            )
            meta = {"agent": label, "run": run, "train_steps": steps, "split": split, "backend": args.backend}
            summary.write([{**meta, **r}])
            episodes.write([{**meta, **e} for e in ep_log])
            print(
                f"{label:11s} {run:22s} {steps:>8s} {split:5s} {c:8s} success {r['success_rate']:.2f}  "
                f"disc_return {r['mean_discounted_return']:7.1f}  steps {r['mean_steps_to_goal']:.0f}",
                flush=True,
            )
    print(f"wrote {summary.path} and {episodes.path}")


if __name__ == "__main__":
    main()
