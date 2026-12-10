"""Course JSON loader (format from PLAN.md section 3).

{
  "name": "train_1",
  "start": [0.5, 1.0, 1.5],          feet position
  "start_yaw": 0,                     degrees, see spec.py for the convention
  "goal": [0, 0, 18],                 the block to stand on
  "checkpoints": [[0, 0, 6], ...],    blocks to stand on, in order (goal excluded)
  "blocks": [{"from": [-1, 0, 0], "to": [1, 0, 3], "type": "stone"}, ...],
  "fail_y": -1                        feet below this = fail
}

Coordinates are course-local. The real env adds each atlas copy's offset when it
builds the course and teleports the bot; obs.py only ever sees local positions
relative to the bot, so the offset never matters to the agent.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .spec import CELL_AIR, CELL_GOAL, CELL_HAZARD, CELL_SOLID

HAZARD_TYPES = {"lava", "minecraft:lava"}
REPO_ROOT = Path(__file__).resolve().parent.parent
COURSE_DIR = REPO_ROOT / "courses" / "handbuilt"

Block = tuple[int, int, int]


def block_target(b) -> np.ndarray:
    """Feet position when standing in the middle of block b."""
    return np.array([b[0] + 0.5, b[1] + 1.0, b[2] + 0.5], dtype=np.float64)


@dataclass
class Course:
    name: str
    start: np.ndarray
    start_yaw: float
    goal: Block
    checkpoints: list[Block]
    fail_y: float
    solid: set[Block] = field(default_factory=set)
    hazard: set[Block] = field(default_factory=set)
    block_specs: list[dict] = field(default_factory=list)  # raw "blocks" entries, for building in Minecraft

    def cell(self, x: int, y: int, z: int) -> float:
        b = (x, y, z)
        if b == self.goal:
            return CELL_GOAL
        if b in self.solid:
            return CELL_SOLID
        if b in self.hazard:
            return CELL_HAZARD
        return CELL_AIR

    def cell_at(self, x: float, y: float, z: float) -> float:
        return self.cell(math.floor(x), math.floor(y), math.floor(z))

    def bounds(self) -> tuple[Block, Block]:
        """(min, max) block corners covering every block and the start position."""
        cells = self.solid | self.hazard | {self.goal, tuple(int(math.floor(v)) for v in self.start)}
        lo = tuple(min(c[i] for c in cells) for i in range(3))
        hi = tuple(max(c[i] for c in cells) for i in range(3))
        return lo, hi

    def path_targets(self) -> list[np.ndarray]:
        """Checkpoint feet positions followed by the goal's."""
        return [block_target(c) for c in self.checkpoints] + [block_target(self.goal)]


def _expand(frm, to) -> set[Block]:
    (x0, y0, z0), (x1, y1, z1) = frm, to
    return {
        (x, y, z)
        for x in range(min(x0, x1), max(x0, x1) + 1)
        for y in range(min(y0, y1), max(y0, y1) + 1)
        for z in range(min(z0, z1), max(z0, z1) + 1)
    }


def course_from_dict(d: dict) -> Course:
    solid, hazard = set(), set()
    for spec in d["blocks"]:
        cells = _expand(spec["from"], spec["to"])
        if spec["type"] in HAZARD_TYPES:
            hazard |= cells
        elif spec["type"] not in ("air", "minecraft:air"):
            solid |= cells
    goal = tuple(d["goal"])
    solid.add(goal)
    return Course(
        name=d["name"],
        start=np.array(d["start"], dtype=np.float64),
        start_yaw=float(d.get("start_yaw", 0.0)),
        goal=goal,
        checkpoints=[tuple(c) for c in d.get("checkpoints", [])],
        fail_y=float(d["fail_y"]),
        solid=solid,
        hazard=hazard - solid,
        block_specs=list(d["blocks"]),
    )


def load_course(name_or_path: str) -> Course:
    """'train_1' -> courses/handbuilt/train_1.json, or any path to a .json."""
    p = Path(name_or_path)
    if p.suffix != ".json":
        p = COURSE_DIR / f"{name_or_path}.json"
    with open(p) as f:
        return course_from_dict(json.load(f))


TRAIN_COURSES = ["train_1", "train_2", "train_3"]
TEST_COURSES = ["test_1", "test_2", "test_3"]
