"""Plots and tables for the slides and report (owner: Jack).

    python -m scripts.plot all --runs runs/ppo_minecraft_seed* runs/dqn_minecraft_seed* \
        --eval results/eval.csv --checkpoints results/checkpoints_ppo/eval.csv results/checkpoints_dqn/eval.csv results/eval.csv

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
    success_overall.png      headline: eval success per agent, train vs test courses (for slides)
    outcomes_over_training.png  share of goal / lava / fall / timeout episodes vs env steps
    training_summary.md/.csv steps, wall time, fps, episodes, steps to reach 50% / 80% success
    course_maps.png          top-down map of every course (data set section)
    system_diagram.png       block diagram of the training setup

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


def _kfmt(ax) -> None:
    """x axis in environment steps: 200k instead of 200000."""
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if abs(v) >= 1e6 else f"{v / 1e3:g}k" if v else "0"))


def _style(ax) -> None:
    _kfmt(ax)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, out: str, rect=None) -> None:
    fig.tight_layout(rect=rect)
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


def plot_outcomes_over_training(run_dirs: list[str], out: str, window: int = 500) -> None:
    """Stacked share of goal / lava / fall / timeout over a rolling window of training episodes."""
    runs = [d for d in run_dirs if read_monitor(d)]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(6.5 * len(runs), 3.8), squeeze=False)
    for ax, d in zip(axes[0], runs):
        eps = read_monitor(d)
        kind = []
        for r in eps:
            if r["is_success"] == "True":
                kind.append("goal")
            elif r.get("event") == "timeout":
                kind.append("timeout")
            elif r.get("fail_reason") in ("lava", "fall"):
                kind.append(r["fail_reason"])
            else:
                kind.append("other")
        k = min(window, len(eps))
        xs = np.array([r["cum_steps"] for r in eps], dtype=float)[k - 1:]
        shares = [np.convolve(np.array([x == o for x in kind], dtype=float), np.ones(k) / k, mode="valid")
                  for o, _ in OUTCOMES]
        ax.stackplot(xs, *shares, colors=[c for _, c in OUTCOMES], labels=[o for o, _ in OUTCOMES])
        ax.set(title=f"{os.path.basename(os.path.normpath(d))}: how training episodes end (last {k})",
               xlabel="environment steps", ylabel="share of episodes", ylim=(0, 1), xlim=(xs[0], xs[-1]))
        ax.spines[["top", "right"]].set_visible(False)
        _kfmt(ax)
    axes[0][-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _save(fig, out)


def write_training_summary(run_dirs: list[str], out_md: str, out_csv: str, window: int = 100) -> None:
    import json
    table = []
    for d in run_dirs:
        info = {}
        if os.path.exists(os.path.join(d, "run_info.json")):
            with open(os.path.join(d, "run_info.json")) as f:
                info = json.load(f)
        eps = read_monitor(d)
        succ = np.array([r["is_success"] == "True" for r in eps], dtype=float)
        row = {"run": os.path.basename(os.path.normpath(d)), "algo": info.get("algo", ""),
               "env_steps": info.get("num_timesteps", eps[-1]["cum_steps"] if eps else 0),
               "wall_hours": round(info.get("wall_seconds", float("nan")) / 3600, 2),
               "steps_per_sec": info.get("mean_fps", ""), "bots": info.get("n_envs", ""),
               "episodes": len(eps), "successes": int(succ.sum())}
        if len(succ) >= window:
            rolling = np.convolve(succ, np.ones(window) / window, mode="valid")
            steps = np.array([r["cum_steps"] for r in eps])[window - 1:]
            row["final_success_last100"] = round(float(rolling[-1]), 3)
            row["best_success_last100"] = round(float(rolling.max()), 3)
            for t in (0.5, 0.8):
                hit = np.nonzero(rolling >= t)[0]
                row[f"steps_to_{int(t * 100)}pct"] = int(steps[hit[0]]) if len(hit) else "never"
        table.append(row)
    if not table:
        return
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    with open(out_md, "w") as f:
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in table:
            f.write("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |\n")
    print(f"wrote {out_md} and {out_csv}")


# ---------------------------------------------------------------------- eval
def plot_success_overall(rows, out: str) -> None:
    """One bar per agent and split: mean success over the courses of that split."""
    agents = list(dict.fromkeys(r["agent"] for r in rows))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.38
    for si, (split, color) in enumerate((("train", "#2a6fdb"), ("test", "#e07a1f"))):
        means = []
        for a in agents:
            v = [_num(r["success_rate"]) for r in rows if r["agent"] == a and r["split"] == split]
            means.append(np.nanmean(v) if v else 0.0)
        xs = np.arange(len(agents)) + (si - 0.5) * width
        bars = ax.bar(xs, means, width, color=color, label=f"{split} courses")
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.015, f"{m:.0%}", ha="center", fontsize=9)
    ax.set_xticks(range(len(agents)))
    ax.set_xticklabels(agents)
    ax.set(ylabel="success rate", ylim=(0, 1.1), title="Evaluation success: training vs unseen test courses")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    _save(fig, out)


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
    plot_success_overall(rows, os.path.join(out_dir, "success_overall.png"))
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


# ------------------------------------------------------------------- figures
def plot_course_maps(out: str) -> None:
    """Top-down map of every hand-built course: stone, lava, start, checkpoints, goal."""
    from parkour_env.courses import COURSE_DIR, load_course
    names = sorted(p[:-5] for p in os.listdir(COURSE_DIR) if p.endswith(".json"))
    names = [n for n in names if n.startswith("train")] + [n for n in names if not n.startswith("train")]
    cols = 3
    fig, axes = plt.subplots((len(names) + cols - 1) // cols, cols, figsize=(4.2 * cols, 4.6 * ((len(names) + cols - 1) // cols)))
    for ax, name in zip(np.ravel(axes), names):
        c = load_course(name)
        (x0, _, z0), (x1, _, z1) = c.bounds()
        top: dict[tuple, str] = {}
        for (x, y, z) in c.hazard:
            top.setdefault((x, z), "lava")
        for (x, y, z) in c.solid:
            top[(x, z)] = "stone"
        grid = np.full((z1 - z0 + 1, x1 - x0 + 1), np.nan)
        for (x, z), t in top.items():
            grid[z - z0, x - x0] = {"lava": 0, "stone": 1}[t]
        from matplotlib.colors import ListedColormap
        ax.imshow(grid, origin="lower", cmap=ListedColormap(["#d9622b", "#8c8c8c"]), vmin=0, vmax=1,
                  extent=(x0, x1 + 1, z0, z1 + 1))
        gx, _, gz = c.goal
        ax.add_patch(plt.Rectangle((gx, gz), 1, 1, color="#f2c230", label="goal"))
        for i, (cx, _, cz) in enumerate(c.checkpoints):
            ax.add_patch(plt.Rectangle((cx + 0.2, cz + 0.2), 0.6, 0.6, fill=False, ec="#2a6fdb", lw=1.5,
                                       label="checkpoint" if i == 0 else None))
        ax.plot(c.start[0], c.start[2], "o", color="#2e9e5b", ms=8, label="start")
        ax.set_facecolor("#dcebf7")  # air: falling through a gap ends the episode
        ax.set_title(f"{name} ({'train' if name.startswith('train') else 'test'})")
        ax.set_xlabel("x")
        ax.set_ylabel("z (forward)")
        ax.set_aspect("equal")
    for ax in np.ravel(axes)[len(names):]:
        ax.axis("off")
    from matplotlib.patches import Patch
    handles = [Patch(color="#8c8c8c", label="stone"), Patch(color="#d9622b", label="lava (fail)"),
               Patch(color="#dcebf7", label="gap (fall = fail)")] + np.ravel(axes)[0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    fig.suptitle("Courses, top-down (z = forward; agents start facing +z)")
    _save(fig, out, rect=(0, 0.04, 1, 1))


def plot_system_diagram(out: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.axis("off")
    boxes = {
        "sb3": (0.02, 0.35, 0.2, 0.3, "Stable-Baselines3\nPPO / DQN\n(PyTorch policy)"),
        "env": (0.3, 0.35, 0.2, 0.3, "ParkourVecEnv\n(Gymnasium VecEnv)\n145-dim obs, 7 actions,\nreward, termination"),
        "bots": (0.58, 0.35, 0.18, 0.3, "Bot server (Node.js)\n16 Mineflayer bots\nWebSocket JSON"),
        "mc": (0.83, 0.35, 0.15, 0.3, "Paper 1.21.4\nMinecraft server"),
        "rcon": (0.3, 0.0, 0.2, 0.2, "RCON: build course copies,\ngamerules, respawn"),
        "logs": (0.02, 0.0, 0.2, 0.2, "monitor.csv, progress.csv,\ncheckpoints, eval CSVs"),
    }
    for x, y, w, h, text in boxes.values():
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="#eef3fb", ec="#2a6fdb", lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)

    def arrow(a, b, label, dy=0.0):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.04 + dy, label, ha="center", fontsize=8.5, color="#333")

    arrow((0.22, 0.55), (0.3, 0.55), "actions")
    arrow((0.3, 0.45), (0.22, 0.45), "obs, reward", dy=-0.1)
    arrow((0.5, 0.55), (0.58, 0.55), "step / reset")
    arrow((0.58, 0.45), (0.5, 0.45), "per-tick states", dy=-0.1)
    arrow((0.76, 0.5), (0.83, 0.5), "")
    arrow((0.4, 0.35), (0.4, 0.2), "")
    arrow((0.5, 0.1), (0.9, 0.35), "RCON")
    arrow((0.12, 0.35), (0.12, 0.2), "")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 0.75)
    ax.set_title("Training setup: one Python process drives 16 bots in real Minecraft (2 game ticks per action)")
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
    f = sub.add_parser("figures")
    f.add_argument("--out-dir", default="results")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    o = args.out_dir
    if args.cmd in ("curves", "all") and getattr(args, "runs", None):
        plot_curves(args.runs, os.path.join(o, "learning_curves.png"))
    if args.cmd in ("courses", "all") and getattr(args, "runs", None):
        plot_per_course(args.runs, os.path.join(o, "learning_per_course.png"))
        plot_outcomes_over_training(args.runs, os.path.join(o, "outcomes_over_training.png"))
        write_training_summary(args.runs, os.path.join(o, "training_summary.md"), os.path.join(o, "training_summary.csv"))
    if args.cmd in ("figures", "all"):
        plot_course_maps(os.path.join(o, "course_maps.png"))
        plot_system_diagram(os.path.join(o, "system_diagram.png"))
    if args.cmd == "eval" or (args.cmd == "all" and args.eval):
        plot_eval(args.csv if args.cmd == "eval" else args.eval, o)
    if args.cmd == "checkpoints" or (args.cmd == "all" and args.checkpoints):
        plot_checkpoints(args.csv if args.cmd == "checkpoints" else args.checkpoints, os.path.join(o, "generalization.png"))


if __name__ == "__main__":
    main()
