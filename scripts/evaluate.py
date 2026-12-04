"""Evaluate agents on the train and unseen test courses (owner: Jack).

    python -m scripts.evaluate --agents random rule_based \
        ppo=runs/ppo_mock_seed0 ppo=runs/ppo_mock_seed1 dqn=runs/dqn_mock_seed0

`ppo=<run dir>` loads <run dir>/model.zip (+ vecnormalize.pkl if present).
Several runs with the same label (ppo, dqn) are seeds of one algorithm;
plot.py averages them and draws error bars. Use label:path to rename,
e.g. ppo_fixed=runs/ppo_fixed_seed0.

Writes results/eval.csv: one row per (agent, run, course).
"""

from __future__ import annotations

import argparse
import csv
import os

from agents.baselines import RandomAgent, RuleBasedAgent
from agents.evaluation import evaluate_course
from parkour_env.courses import TEST_COURSES, TRAIN_COURSES


def load(spec: str):
    """Returns (label, run, policy, vecnormalize_path)."""
    if spec == "random":
        return "random", "-", RandomAgent(seed=0), None
    if spec == "rule_based":
        return "rule_based", "-", RuleBasedAgent(), None
    label, run_dir = spec.split("=", 1)
    algo = label.split("_")[0]
    from stable_baselines3 import DQN, PPO

    cls = {"ppo": PPO, "dqn": DQN}[algo]
    model = cls.load(os.path.join(run_dir, "model.zip"), device="cpu")
    vn = os.path.join(run_dir, "vecnormalize.pkl")
    return label, os.path.basename(os.path.normpath(run_dir)), model, vn if os.path.exists(vn) else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agents", nargs="+", required=True)
    p.add_argument("--split", choices=["train", "test", "both"], default="both")
    p.add_argument("--backend", choices=["mock", "minecraft"], default="mock")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--n-envs", type=int, default=10)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--out", default="results/eval.csv")
    args = p.parse_args()

    courses = []
    if args.split in ("train", "both"):
        courses += TRAIN_COURSES
    if args.split in ("test", "both"):
        courses += TEST_COURSES

    rows = []
    for spec in args.agents:
        label, run, policy, vn = load(spec)
        for c in courses:
            r = evaluate_course(
                policy, c, episodes=args.episodes, backend=args.backend, n_envs=args.n_envs,
                deterministic=not args.stochastic, vec_normalize_path=vn,
            )
            r = {"agent": label, "run": run, "split": "train" if c in TRAIN_COURSES else "test", **r}
            rows.append(r)
            print(
                f"{label:11s} {run:20s} {r['split']:5s} {c:8s} success {r['success_rate']:.2f}  "
                f"disc_return {r['mean_discounted_return']:7.1f}  steps {r['mean_steps_to_goal']:.0f}"
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
