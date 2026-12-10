"""Episode events shared by the mock env and the real ParkourVecEnv, so "goal"
and "fail" mean exactly the same thing on both backends.

course_event(course, pos, on_ground) -> "none" | "goal" | "fail"
pos is the feet position in COURSE-LOCAL coordinates.
"""

from __future__ import annotations

import math

from .courses import Course
from .spec import CELL_HAZARD

PLAYER_HALF_WIDTH = 0.3


def course_event(course: Course, pos, on_ground: bool) -> str:
    x, y, z = pos
    if course.cell_at(x, y, z) == CELL_HAZARD or (on_ground and course.cell_at(x, y - 1, z) == CELL_HAZARD):
        return "fail"
    if y < course.fail_y:
        return "fail"
    gx, gy, gz = course.goal
    if (
        on_ground
        and math.floor(y - 1 + 1e-6) == gy
        and abs(x - (gx + 0.5)) <= 0.5 + PLAYER_HALF_WIDTH
        and abs(z - (gz + 0.5)) <= 0.5 + PLAYER_HALF_WIDTH
    ):
        return "goal"
    return "none"
