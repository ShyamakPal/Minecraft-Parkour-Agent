"""Builds the Canvas submission: submission/project/ and submission/project.zip.

    conda activate parkour
    python submission/build.py

Copies our code into project/src/, a small data sample (< 5 MB, models included) into project/data/,
runs project.ipynb (must finish in under a minute) and exports project.html, then zips project/.
Inputs: the repo's code, runs/*_minecraft_seed0 and results/. Sources it keeps: submission/project.ipynb
and submission/README.md (the README that goes into project/).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "project"
DATA_LIMIT = 5 * 1024 * 1024
RUNS = {"ppo": REPO / "runs" / "ppo_minecraft_seed0", "dqn": REPO / "runs" / "dqn_minecraft_seed0"}

SRC = [  # (repo path, path under project/src)
    ("parkour_env", "parkour_env"),
    ("agents", "agents"),
    ("scripts", "scripts"),
    ("tests", "tests"),
    ("courses/handbuilt", "courses/handbuilt"),
    ("configs", "configs"),
    ("bot_server/index.js", "bot_server/index.js"),
    ("bot_server/package.json", "bot_server/package.json"),
    ("bot_server/package-lock.json", "bot_server/package-lock.json"),
    ("requirements.txt", "requirements.txt"),
    ("pytest.ini", "pytest.ini"),
    ("README.md", "README_repo.md"),
    ("server_config", "server_config"),
]


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".DS_Store"))
    else:
        shutil.copy2(src, dst)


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
    frames = [pd.read_csv(REPO / "results" / f"checkpoints_{a}" / "eval.csv") for a in RUNS]
    final = pd.read_csv(REPO / "results" / "eval.csv")
    frames.append(final[final["agent"].isin(list(RUNS))])
    df = pd.concat(frames)
    df["train_steps"] = df["train_steps"].astype(int)
    return df.drop_duplicates(["agent", "train_steps", "course"], keep="last").sort_values(["agent", "train_steps", "course"])


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for rel, dst in SRC:
        copy(REPO / rel, OUT / "src" / dst)

    data = OUT / "data"
    copy(RUNS["ppo"] / "model.zip", data / "models" / "ppo_model.zip")
    copy(RUNS["ppo"] / "vecnormalize.pkl", data / "models" / "ppo_vecnormalize.pkl")
    copy(RUNS["dqn"] / "model.zip", data / "models" / "dqn_model.zip")
    copy(REPO / "results" / "eval.csv", data / "eval.csv")
    copy(REPO / "results" / "eval_episodes.csv", data / "eval_episodes.csv")
    copy(REPO / "results" / "training_summary.csv", data / "training_summary.csv")
    training_curves().to_csv(data / "training_curves.csv", index=False)
    checkpoint_eval().to_csv(data / "checkpoint_eval.csv", index=False)
    data_size = sum(p.stat().st_size for p in data.rglob("*") if p.is_file())
    print(f"data/: {data_size / 1e6:.2f} MB")
    if data_size > DATA_LIMIT:
        sys.exit("data/ is over 5 MB")

    copy(HERE / "README.md", OUT / "README.md")
    copy(HERE / "project.ipynb", OUT / "project.ipynb")
    t = time.time()
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=120", "project.ipynb"], cwd=OUT, check=True)
    print(f"notebook executed in {time.time() - t:.1f} s (including kernel start)")
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "project.ipynb"], cwd=OUT, check=True)

    for junk in OUT.rglob(".DS_Store"):  # Finder adds these when the folder is opened
        junk.unlink()
    # every file in project/ must be listed in README.md
    readme = (OUT / "README.md").read_text()
    top = sorted({p.relative_to(OUT).parts[0] if p.parent == OUT else "/".join(p.relative_to(OUT).parts[:2])
                  for p in OUT.rglob("*") if p.is_file()})
    missing = [t for t in top if t not in readme]
    if missing:
        sys.exit(f"README.md does not describe: {missing}")

    zip_path = shutil.make_archive(str(HERE / "project"), "zip", root_dir=HERE, base_dir="project")
    print(f"wrote {zip_path} ({Path(zip_path).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
