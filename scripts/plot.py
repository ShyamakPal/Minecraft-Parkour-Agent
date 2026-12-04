"""Plots for the slides and report (owner: Jack).

    python -m scripts.plot curves runs/ppo_mock_seed* runs/dqn_mock_seed*
    python -m scripts.plot eval results/eval.csv

curves: success rate and mean return vs env steps from each run's progress.csv.
        Runs are grouped by name with the seed suffix removed, so seeds of one
        algorithm become one line (mean) with a shaded min-max band.
eval:   success rate per course per agent; seeds averaged, error bars = std.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#2a6fdb", "#e07a1f", "#2e9e5b", "#c23b5a", "#7b5cc4", "#6b6b6b"]


def _read(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def plot_curves(run_dirs: list[str], out: str) -> None:
    groups: dict[str, list[str]] = defaultdict(list)
    for d in run_dirs:
        groups[re.sub(r"_seed\d+$", "", os.path.basename(os.path.normpath(d)))].append(d)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for gi, (name, dirs) in enumerate(groups.items()):
        c = COLORS[gi % len(COLORS)]
        for ax, col in zip(axes, ["rollout/success_rate", "rollout/ep_rew_mean"]):
            curves = []
            for d in dirs:
                rows = _read(os.path.join(d, "progress.csv"))
                xs = np.array([_num(r["time/total_timesteps"]) for r in rows])
                ys = np.array([_num(r.get(col)) for r in rows])
                curves.append((xs, ys))
            grid = np.linspace(0, min(x.max() for x, _ in curves), 200)
            ys = np.array([np.interp(grid, x[~np.isnan(y)], y[~np.isnan(y)]) for x, y in curves])
            label = f"{name} (n={len(dirs)})" if len(dirs) > 1 else name
            ax.plot(grid, ys.mean(0), color=c, label=label)
            if len(dirs) > 1:
                ax.fill_between(grid, ys.min(0), ys.max(0), color=c, alpha=0.15)
    axes[0].set(title="Training success rate", xlabel="environment steps", ylim=(-0.02, 1.02))
    axes[1].set(title="Mean episode return (training)", xlabel="environment steps")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def plot_eval(csv_path: str, out: str) -> None:
    rows = _read(csv_path)
    agents = list(dict.fromkeys(r["agent"] for r in rows))
    courses = list(dict.fromkeys(r["course"] for r in rows))
    split = {r["course"]: r["split"] for r in rows}
    vals: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        vals[(r["agent"], r["course"])].append(_num(r["success_rate"]))

    width = 0.8 / len(agents)
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(courses)), 4.2))
    for i, a in enumerate(agents):
        xs = [j + (i - (len(agents) - 1) / 2) * width for j in range(len(courses))]
        means = [np.mean(vals[(a, c)]) for c in courses]
        stds = [np.std(vals[(a, c)]) if len(vals[(a, c)]) > 1 else 0 for c in courses]
        n = len(vals[(a, courses[0])])
        ax.bar(xs, means, width, yerr=stds if n > 1 else None, capsize=3,
               label=f"{a} (n={n})" if n > 1 else a, color=COLORS[i % len(COLORS)])
    ax.set_xticks(range(len(courses)))
    ax.set_xticklabels([f"{c}\n({split[c]})" for c in courses])
    ax.set(ylabel="success rate", ylim=(0, 1.08), title="Success rate by course (100 episodes each)")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(agents), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curves")
    c.add_argument("runs", nargs="+")
    c.add_argument("--out", default="results/learning_curves.png")
    e = sub.add_parser("eval")
    e.add_argument("csv")
    e.add_argument("--out", default="results/success_by_course.png")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    (plot_curves(args.runs, args.out) if args.cmd == "curves" else plot_eval(args.csv, args.out))


if __name__ == "__main__":
    main()
