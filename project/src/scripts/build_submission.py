"""Builds the Canvas submission, project.zip at the repo root, from project/.

    cd project/src && python -m scripts.build_submission

1. Refreshes project/data/ (< 5 MB, models included) from runs/ and results/.
2. Runs project/project.ipynb in place (must finish in under a minute) and exports project.html.
3. Checks that project/README.md names every file that goes into the zip.
4. Zips project/ into project.zip, without src/runs, src/results (too big; their key numbers are in data/)
   and caches. The repo README goes in as src/README_repo.md.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent      # project/src
PROJECT = SRC.parent                              # project/
REPO = PROJECT.parent
DATA = PROJECT / "data"
ZIP = REPO / "project.zip"
DATA_LIMIT = 5 * 1024 * 1024
RUNS = {"ppo": SRC / "runs" / "ppo_minecraft_seed0", "dqn": SRC / "runs" / "dqn_minecraft_seed0"}
EXCLUDE_DIRS = {SRC / "runs", SRC / "results"}
EXCLUDE_NAMES = {"__pycache__", ".pytest_cache", ".DS_Store", "node_modules", ".ipynb_checkpoints"}


def training_curves() -> pd.DataFrame:
    """Every 100th episode of each run's monitor.csv: cumulative steps and success over the last 100 episodes."""
    parts = []
    for algo, run in RUNS.items():
        m = pd.read_csv(run / "monitor.csv", skiprows=1)
        m["steps"] = m["l"].cumsum()
        m["success_last100"] = m["is_success"].astype(float).rolling(100, min_periods=100).mean()
        m["return_last100"] = m["r"].rolling(100, min_periods=100).mean()
        m["length_last100"] = m["l"].rolling(100, min_periods=100).mean()
        m["episode"] = range(1, len(m) + 1)
        s = m.iloc[99::100][["episode", "steps", "success_last100", "return_last100", "length_last100"]]
        parts.append(s.assign(algo=algo))
    return pd.concat(parts).round(4)


def checkpoint_eval() -> pd.DataFrame:
    """Checkpoint curves (20 episodes/course) plus the final models (100 episodes/course)."""
    frames = [pd.read_csv(SRC / "results" / f"checkpoints_{a}" / "eval.csv") for a in RUNS]
    final = pd.read_csv(SRC / "results" / "eval.csv")
    frames.append(final[final["agent"].isin(list(RUNS))])
    df = pd.concat(frames)
    df["train_steps"] = df["train_steps"].astype(int)
    return df.drop_duplicates(["agent", "train_steps", "course"], keep="last").sort_values(["agent", "train_steps", "course"])


def refresh_data() -> None:
    (DATA / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy2(RUNS["ppo"] / "model.zip", DATA / "models" / "ppo_model.zip")
    shutil.copy2(RUNS["ppo"] / "vecnormalize.pkl", DATA / "models" / "ppo_vecnormalize.pkl")
    shutil.copy2(RUNS["dqn"] / "model.zip", DATA / "models" / "dqn_model.zip")
    for name in ("eval.csv", "eval_episodes.csv", "training_summary.csv"):
        shutil.copy2(SRC / "results" / name, DATA / name)
    training_curves().to_csv(DATA / "training_curves.csv", index=False)
    checkpoint_eval().to_csv(DATA / "checkpoint_eval.csv", index=False)
    size = sum(p.stat().st_size for p in DATA.rglob("*") if p.is_file())
    print(f"data/: {size / 1e6:.2f} MB")
    if size > DATA_LIMIT:
        sys.exit("data/ is over 5 MB")


def run_notebook() -> None:
    t = time.time()
    jupyter = [sys.executable, "-m", "jupyter", "nbconvert"]
    subprocess.run(jupyter + ["--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=120",
                              "project.ipynb"], cwd=PROJECT, check=True)
    print(f"notebook executed in {time.time() - t:.1f} s (including kernel start)")
    subprocess.run(jupyter + ["--to", "html", "project.ipynb"], cwd=PROJECT, check=True)


def zipped_files() -> list[Path]:
    files = []
    for p in sorted(PROJECT.rglob("*")):
        if not p.is_file() or EXCLUDE_NAMES & set(p.parts):
            continue
        if any(d in p.parents for d in EXCLUDE_DIRS):
            continue
        files.append(p)
    return files


def main() -> None:
    refresh_data()
    run_notebook()
    files = zipped_files()

    # every file (or, for data/ and src/, every second-level folder or file) must be in README.md
    readme = (PROJECT / "README.md").read_text()
    names = {"/".join(p.relative_to(PROJECT).parts[:2]) for p in files} | {"src/README_repo.md"}
    missing = sorted(n for n in names if n not in readme)
    if missing:
        sys.exit(f"project/README.md does not describe: {missing}")

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path("project") / p.relative_to(PROJECT))
        z.write(REPO / "README.md", "project/src/README_repo.md")
    print(f"wrote {ZIP} ({ZIP.stat().st_size / 1e6:.2f} MB, {len(files) + 1} files)")


if __name__ == "__main__":
    main()
