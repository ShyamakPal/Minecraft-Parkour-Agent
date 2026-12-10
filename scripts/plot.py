"""Plots and tables for the slides and report (owner: Jack).

    python -m scripts.plot all --runs runs/ppo_minecraft_seed* runs/dqn_minecraft_seed* \
        --eval results/eval.csv --checkpoints results/checkpoints_ppo/eval.csv results/checkpoints_dqn/eval.csv

Or one at a time:
    python -m scripts.plot curves runs/ppo_minecraft_seed* runs/dqn_minecraft_seed*
    python -m scripts.plot courses runs/ppo_minecraft_seed* runs/dqn_minecraft_seed*
    python -m scripts.plot eval results/eval.csv
    python -m scripts.plot checkpoints results/checkpoints_ppo/eval.csv results/checkpoints_dqn/eval.csv

Outputs (in --out-dir, default results/):
    learning_curves.png      success rate, mean return, episode length vs env steps (progress.csv)
    learning_per_course.png  training success per course vs env steps (monitor.csv)
    success_by_course.png    eval success rate per course and agent
    steps_to_goal.png        eval steps to goal (successful episodes) per course and agent
    failure_breakdown.png    eval outcome shares (goal / lava / fall / timeout / other), train vs test
    eval_table.md / .csv     agent x split summary (mean +- std over seeds)
    generalization.png       success on train vs test courses vs training steps (checkpoints)

Runs are grouped by name with the "_seed<N>" suffix removed, so seeds of one algorithm
become one line (mean) with a min-max band, or one bar with a std error bar.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#2a6fdb", "#e07a1f", "#2e9e5b", "#c23b5a", "#7b5cc4", "#6b6b6b"]
OUTCOMES = [("goal", "#2e9e5b"), ("lava", "#c23b5a"), ("fall", "#e07a1f"), ("timeout", "#6b6b6b"), ("other", "#7b5cc4")]


def _read(path: str) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _group(run_dirs: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for d in run_dirs:
        groups[re.sub(r"_seed\d+$", "", os.path.basename(os.path.normpath(d)))].append(d)
    return groups


def _style(ax) -> None:
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, out: str) -> None:
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def read_progress(run_dir: str) -> list[dict]:
    """progress.csv of the run plus any resume<k>/progress.csv, in step order."""
    rows = []
    for p in [os.path.join(run_dir, "progress.csv")] + sorted(glob.glob(os.path.join(run_dir, "resume*", "progress.csv"))):
        if os.path.exists(p):
            rows += _read(p)
    rows.sort(key=lambda r: _num(r["time/total_timesteps"]))
    return rows


def read_monitor(run_dir: str) -> list[dict]:
    """Episodes from monitor.csv (+ resume<k>/monitor.csv) with cumulative env steps."""
    rows = []
    for p in [os.path.join(run_dir, "monitor.csv")] + sorted(glob.glob(os.path.join(run_dir, "resume*", "monitor.csv"))):
        if os.path.exists(p):
            rows += _read(p)
    total = 0
    for r in rows:
        total += int(_num(r["l"]))
        r["cum_steps"] = total
    return rows


def _band(ax, curves, color, label) -> None:
    curves = [(x[~np.isnan(y)], y[~np.isnan(y)]) for x, y in curves]
    curves = [(x, y) for x, y in curves if len(x) > 1]
    if not curves:
        return
    grid = np.linspace(max(x.min() for x, _ in curves), min(x.max() for x, _ in curves), 200)
    ys = np.array([np.interp(grid, x, y) for x, y in curves])
    ax.plot(grid, ys.mean(0), color=color, label=label)
    if len(curves) > 1:
        ax.fill_between(grid, ys.min(0), ys.max(0), color=color, alpha=0.15)


# ------------------------------------------------------------------ training
def plot_curves(run_dirs: list[str], out: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cols = [("rollout/success_rate", "Training success rate (last 100 episodes)"),
            ("rollout/ep_rew_mean", "Mean episode return (last 100 episodes)"),
            ("rollout/ep_len_mean", "Mean episode length, steps (last 100 episodes)")]
    for gi, (name, dirs) in enumerate(_group(run_dirs).items()):
        label = f"{name} (n={len(dirs)})" if len(dirs) > 1 else name
        for ax, (col, _) in zip(axes, cols):
            curves = []
            for d in dirs:
                rows = read_progress(d)
                curves.append((np.array([_num(r["time/total_timesteps"]) for r in rows]),
                               np.array([_num(r.get(col)) for r in rows])))
            _band(ax, curves, COLORS[gi % len(COLORS)], label)
    for ax, (_, title) in zip(axes, cols):
        ax.set(title=title, xlabel="environment steps")
        _style(ax)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(frameon=False)
    _save(fig, out)


def plot_per_course(run_dirs: list[str], out: str, window: int = 100) -> None:
    groups = _group(run_dirs)
    courses = sorted({r["course"] for d in run_dirs for r in read_monitor(d)})
    if not courses:
        print("no monitor.csv episodes found; skipping per-course curves")
        return
    fig, axes = plt.subplots(1, len(courses), figsize=(4.5 * len(courses), 3.8), squeeze=False)
    for gi, (name, dirs) in enumerate(groups.items()):
        for ax, course in zip(axes[0], courses):
            curves = []
            for d in dirs:
                eps = [r for r in read_monitor(d) if r["course"] == course]
                if len(eps) < 2:
                    continue
                succ = np.array([r["is_success"] == "True" for r in eps], dtype=float)
                k = min(window, len(succ))
                rolling = np.convolve(succ, np.ones(k) / k, mode="valid")
                xs = np.array([r["cum_steps"] for r in eps], dtype=float)[k - 1:]
                curves.append((xs, rolling))
            _band(ax, curves, COLORS[gi % len(COLORS)], name)
    for ax, course in zip(axes[0], courses):
        ax.set(title=f"{course}: success (last {window} episodes)", xlabel="environment steps", ylim=(-0.02, 1.02))
        _style(ax)
    axes[0][0].legend(frameon=False)
    _save(fig, out)


# ---------------------------------------------------------------------- eval
def _agent_course_values(rows, col):
    vals: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        vals[(r["agent"], r["course"])].append(_num(r[col]))
    return vals


def _bars(rows, col, ylabel, title, out, ylim=None, se_col=None) -> None:
    agents = list(dict.fromkeys(r["agent"] for r in rows))
    courses = list(dict.fromkeys(r["course"] for r in rows))
    split = {r["course"]: r["split"] for r in rows}
    vals = _agent_course_values(rows, col)
    ses = _agent_course_values(rows, se_col) if se_col else {}
    width = 0.8 / len(agents)
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(courses)), 4.2))
    for i, a in enumerate(agents):
        xs = [j + (i - (len(agents) - 1) / 2) * width for j in range(len(courses))]
        means, errs = [], []
        for c in courses:
            v = [x for x in vals[(a, c)] if not np.isnan(x)]
            means.append(np.mean(v) if v else 0.0)
            if len(v) > 1:
                errs.append(np.std(v))  # across seeds
            elif se_col and ses.get((a, c)):
                errs.append(ses[(a, c)][0])  # one run: binomial standard error
            else:
                errs.append(0.0)
        n = len(vals[(a, courses[0])])
        ax.bar(xs, means, width, yerr=errs, capsize=3, label=f"{a} (n={n})" if n > 1 else a,
               color=COLORS[i % len(COLORS)])
    ax.set_xticks(range(len(courses)))
    ax.set_xticklabels([f"{c}\n({split[c]})" for c in courses])
    ax.set(ylabel=ylabel, title=title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(agents), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _save(fig, out)


def plot_failures(rows, out: str) -> None:
    agents = list(dict.fromkeys(r["agent"] for r in rows))
    splits = [s for s in ("train", "test") if any(r["split"] == s for r in rows)]
    cols = {"goal": "success_rate", "lava": "fail_lava_rate", "fall": "fail_fall_rate",
            "timeout": "timeout_rate", "other": "fail_other_rate"}
    labels, shares = [], []
    for a in agents:
        for s in splits:
            sel = [r for r in rows if r["agent"] == a and r["split"] == s]
            if not sel:
                continue
            labels.append(f"{a}\n{s}")
            shares.append([np.mean([_num(r.get(cols[o], 0)) for r in sel]) for o, _ in OUTCOMES])
    shares = np.nan_to_num(np.array(shares))
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(labels)), 4.2))
    bottom = np.zeros(len(labels))
    for k, (name, color) in enumerate(OUTCOMES):
        ax.bar(range(len(labels)), shares[:, k], bottom=bottom, color=color, label=name)
        bottom += shares[:, k]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set(ylabel="share of episodes", ylim=(0, 1.02), title="How episodes end (evaluation)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(OUTCOMES), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _save(fig, out)


def write_table(rows, out_md: str, out_csv: str) -> None:
    """agent x split: mean over courses per run, then mean +- std over runs (seeds)."""
    metrics = [("success_rate", "success"), ("mean_discounted_return", "disc. return"),
               ("mean_steps_to_goal", "steps to goal"), ("fail_rate", "fail"), ("timeout_rate", "timeout")]
    table = []
    for a in dict.fromkeys(r["agent"] for r in rows):
        for s in ("train", "test"):
            sel = [r for r in rows if r["agent"] == a and r["split"] == s]
            if not sel:
                continue
            per_run: dict[str, list[dict]] = defaultdict(list)
            for r in sel:
                per_run[(r["run"], r.get("train_steps", ""))].append(r)
            row = {"agent": a, "split": s, "runs": len(per_run)}
            for col, _ in metrics:
                run_means = [np.nanmean([_num(r[col]) for r in rs]) if any(not np.isnan(_num(r[col])) for r in rs)
                             else np.nan for rs in per_run.values()]
                row[col] = float(np.nanmean(run_means)) if not all(np.isnan(run_means)) else float("nan")
                row[col + "_std"] = float(np.nanstd(run_means)) if len(run_means) > 1 else 0.0
            table.append(row)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    lines = ["| agent | split | runs | " + " | ".join(n for _, n in metrics) + " |",
             "|---|---|---|" + "---|" * len(metrics)]
    for row in table:
        cells = []
        for col, _ in metrics:
            m, sd = row[col], row[col + "_std"]
            fmt = "{:.2f}" if col.endswith("rate") else "{:.1f}"
            cells.append("–" if np.isnan(m) else fmt.format(m) + (f" ± {fmt.format(sd)}" if row["runs"] > 1 else ""))
        lines.append(f"| {row['agent']} | {row['split']} | {row['runs']} | " + " | ".join(cells) + " |")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_md} and {out_csv}")


def plot_eval(csv_path: str, out_dir: str) -> None:
    rows = _read(csv_path)
    _bars(rows, "success_rate", "success rate", "Success rate by course", os.path.join(out_dir, "success_by_course.png"),
          ylim=(0, 1.08), se_col="success_rate_se")
    if "mean_steps_to_goal" in rows[0]:
        _bars(rows, "mean_steps_to_goal", "steps (successful episodes)", "Steps to goal by course",
              os.path.join(out_dir, "steps_to_goal.png"))
    if "fail_lava_rate" in rows[0]:
        plot_failures(rows, os.path.join(out_dir, "failure_breakdown.png"))
    write_table(rows, os.path.join(out_dir, "eval_table.md"), os.path.join(out_dir, "eval_table.csv"))


def plot_checkpoints(csv_paths: list[str], out: str) -> None:
    rows = [r for p in csv_paths for r in _read(p) if r.get("train_steps", "-") not in ("-", "")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for gi, agent in enumerate(dict.fromkeys(r["agent"] for r in rows)):
        for split, style in (("train", "-"), ("test", "--")):
            per_run: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
            for r in rows:
                if r["agent"] == agent and r["split"] == split:
                    per_run[r["run"]][int(_num(r["train_steps"]))].append(_num(r["success_rate"]))
            if not per_run:
                continue
            # checkpoints are at the same steps for every seed: average there, band = min/max
            xs = sorted({x for steps in per_run.values() for x in steps})
            by_x = [[np.mean(steps[x]) for steps in per_run.values() if x in steps] for x in xs]
            mean = np.array([np.mean(v) for v in by_x])
            color = COLORS[gi % len(COLORS)]
            n = len(per_run)
            ax.plot(xs, mean, style, marker="o", color=color, label=f"{agent} {split}" + (f" (n={n})" if n > 1 else ""))
            if n > 1:
                ax.fill_between(xs, [min(v) for v in by_x], [max(v) for v in by_x], color=color, alpha=0.15)
    ax.set(title="Success on training vs unseen test courses", xlabel="training steps",
           ylabel="success rate", ylim=(-0.02, 1.02))
    _style(ax)
    ax.legend(frameon=False)
    _save(fig, out)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("curves", "courses"):
        c = sub.add_parser(name)
        c.add_argument("runs", nargs="+")
        c.add_argument("--out-dir", default="results")
    e = sub.add_parser("eval")
    e.add_argument("csv")
    e.add_argument("--out-dir", default="results")
    k = sub.add_parser("checkpoints")
    k.add_argument("csv", nargs="+")
    k.add_argument("--out-dir", default="results")
    a = sub.add_parser("all")
    a.add_argument("--runs", nargs="*", default=[])
    a.add_argument("--eval", default=None)
    a.add_argument("--checkpoints", nargs="*", default=None)
    a.add_argument("--out-dir", default="results")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    o = args.out_dir
    if args.cmd in ("curves", "all") and getattr(args, "runs", None):
        plot_curves(args.runs, os.path.join(o, "learning_curves.png"))
    if args.cmd in ("courses", "all") and getattr(args, "runs", None):
        plot_per_course(args.runs, os.path.join(o, "learning_per_course.png"))
    if args.cmd == "eval" or (args.cmd == "all" and args.eval):
        plot_eval(args.csv if args.cmd == "eval" else args.eval, o)
    if args.cmd == "checkpoints" or (args.cmd == "all" and args.checkpoints):
        plot_checkpoints(args.csv if args.cmd == "checkpoints" else args.checkpoints, os.path.join(o, "generalization.png"))


if __name__ == "__main__":
    main()
