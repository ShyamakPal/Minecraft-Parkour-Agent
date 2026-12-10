"""Course atlas: every course built K times in a grid, once, at startup
(PLAN.md section 1). On reset a bot takes a free copy of its course and is
teleported to that copy's start; nothing is rebuilt during training.

Layout: course r (in the order given) gets row r, copy k gets column k. Each
copy lives in a SLOT x SLOT_HEIGHT x SLOT box that is cleared before building,
so a new run overwrites whatever an earlier run built there.

    world = slot.origin + course-local
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .courses import Course

SLOT = 32          # x/z size of one copy's box
MARGIN = 2         # empty border inside the box
SLOT_BELOW = 4     # box starts this far below local y=0
SLOT_HEIGHT = 16   # box height (local y -4 .. +11)
FILL_LIMIT = 32768
GOAL_BLOCK = "minecraft:gold_block"


@dataclass
class Slot:
    course: str
    copy: int
    origin: np.ndarray   # world position of course-local (0, 0, 0)
    box: tuple[int, int, int, int, int, int]  # world x0 y0 z0 x1 y1 z1 (inclusive)


def _block_id(t: str) -> str:
    return t if ":" in t else f"minecraft:{t}"


def fill_commands(x0, y0, z0, x1, y1, z1, block: str) -> list[str]:
    """/fill, split along x so no command exceeds the 32768-block limit."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    z0, z1 = sorted((z0, z1))
    per_x = (y1 - y0 + 1) * (z1 - z0 + 1)
    step = max(1, FILL_LIMIT // per_x)
    return [
        f"fill {x} {y0} {z0} {min(x + step - 1, x1)} {y1} {z1} {block}"
        for x in range(x0, x1 + 1, step)
    ]


class CourseAtlas:
    def __init__(self, courses: dict[str, Course], copies: int, origin=(1000, 100, 1000)) -> None:
        self.courses = courses
        self.copies = copies
        ox, oy, oz = origin
        self.slots: list[Slot] = []
        self._free: dict[str, list[int]] = {}
        for r, (name, c) in enumerate(courses.items()):
            lo, hi = c.bounds()
            size = [hi[i] - lo[i] + 1 for i in range(3)]
            if size[0] > SLOT - 2 * MARGIN or size[2] > SLOT - 2 * MARGIN:
                raise ValueError(f"course {name} is {size[0]}x{size[2]}; the atlas fits {SLOT - 2 * MARGIN}")
            if lo[1] < -SLOT_BELOW + 1 or hi[1] > SLOT_HEIGHT - SLOT_BELOW - 4:
                raise ValueError(f"course {name} spans y {lo[1]}..{hi[1]}; the atlas fits "
                                 f"{-SLOT_BELOW + 1}..{SLOT_HEIGHT - SLOT_BELOW - 4}")
            self._free[name] = []
            for k in range(copies):
                cx, cz = ox + k * SLOT, oz + r * SLOT
                origin_w = np.array([cx + MARGIN - lo[0], oy, cz + MARGIN - lo[2]], dtype=np.int64)
                box = (cx, oy - SLOT_BELOW, cz, cx + SLOT - 1, oy - SLOT_BELOW + SLOT_HEIGHT - 1, cz + SLOT - 1)
                self._free[name].append(len(self.slots))
                self.slots.append(Slot(name, k, origin_w, box))
        self._warned_full = False

    # ------------------------------------------------------------ building
    # Slots stay force-loaded so a bot teleported there gets its chunks at once.
    def build_commands(self) -> list[str]:
        cmds: list[str] = []
        for s in self.slots:
            c = self.courses[s.course]
            x0, y0, z0, x1, y1, z1 = s.box
            ox, oy, oz = (int(v) for v in s.origin)
            cmds.append(f"forceload add {x0} {z0} {x1} {z1}")
            cmds += fill_commands(x0, y0, z0, x1, y1, z1, "minecraft:air")
            # solid blocks first, lava last (lava needs its walls in place)
            specs = sorted(c.block_specs, key=lambda b: "lava" in b["type"])
            goal_covered = False
            for b in specs:
                (ax, ay, az), (bx, by, bz) = b["from"], b["to"]
                cmds += fill_commands(ox + ax, oy + ay, oz + az, ox + bx, oy + by, oz + bz, _block_id(b["type"]))
                gx, gy, gz = c.goal
                if min(ax, bx) <= gx <= max(ax, bx) and min(ay, by) <= gy <= max(ay, by) and min(az, bz) <= gz <= max(az, bz):
                    goal_covered = "lava" not in b["type"] and b["type"] not in ("air", "minecraft:air")
            if not goal_covered:
                gx, gy, gz = c.goal
                cmds.append(f"setblock {ox + gx} {oy + gy} {oz + gz} {GOAL_BLOCK}")
        return cmds

    # --------------------------------------------------------- allocation
    def acquire(self, course: str, rng: np.random.Generator, preferred_copy: int | None = None) -> int:
        """Take a free copy of course. preferred_copy keeps each bot in its own column
        (copy k of every course is in column k), so resets are short teleports into
        chunks the bot already has instead of trips across the atlas."""
        free = self._free[course]
        if preferred_copy is not None:
            for j, sid in enumerate(free):
                if self.slots[sid].copy == preferred_copy:
                    return free.pop(j)
        if free:
            return free.pop(int(rng.integers(len(free))))
        if not self._warned_full:
            print(f"[atlas] no free copy of {course}; bots will share copies (raise copies=)")
            self._warned_full = True
        ids = [i for i, s in enumerate(self.slots) if s.course == course]
        return ids[int(rng.integers(len(ids)))]

    def chunk_box(self, slot_id: int) -> list[int]:
        """[x0, z0, x1, z1] world blocks the bot needs loaded before it can play this copy."""
        x0, _, z0, x1, _, z1 = self.slots[slot_id].box
        return [x0, z0, x1, z1]

    def release(self, slot_id: int) -> None:
        s = self.slots[slot_id]
        if slot_id not in self._free[s.course]:
            self._free[s.course].append(slot_id)
