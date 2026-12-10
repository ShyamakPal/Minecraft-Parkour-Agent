"""Stand-ins for the Paper server (RCON) and the bot server, used to test
ParkourVecEnv without Minecraft.

FakeRcon executes /fill and /setblock into a block dict, so tests check that
the atlas really builds each course where the env thinks it is. FakeBotClient
moves bots with the mock env's physics inside that world (world coordinates),
reporting one state per tick like bot_server/index.js.
"""

from __future__ import annotations

import math

import numpy as np

from parkour_env.mock_env import MockParkourEnv
from parkour_env.spec import CELL_AIR, CELL_HAZARD, CELL_SOLID, TICKS_PER_ACTION


class FakeRcon:
    def __init__(self) -> None:
        self.world: dict[tuple[int, int, int], str] = {}
        self.log: list[str] = []

    def cmd(self, command: str, check: bool = True) -> str:
        self.log.append(command)
        p = command.split()
        if p[0] == "fill":
            x0, y0, z0, x1, y1, z1 = map(int, p[1:7])
            for x in range(min(x0, x1), max(x0, x1) + 1):
                for y in range(min(y0, y1), max(y0, y1) + 1):
                    for z in range(min(z0, z1), max(z0, z1) + 1):
                        self._set((x, y, z), p[7])
        elif p[0] == "setblock":
            self._set(tuple(map(int, p[1:4])), p[4])
        return ""

    def run(self, commands, check: bool = True) -> None:
        for c in commands:
            self.cmd(c, check)

    def _set(self, b, block: str) -> None:
        if block == "minecraft:air":
            self.world.pop(b, None)
        else:
            self.world[b] = block

    def cell_at(self, x: float, y: float, z: float) -> float:
        b = self.world.get((math.floor(x), math.floor(y), math.floor(z)))
        if b is None:
            return CELL_AIR
        return CELL_HAZARD if "lava" in b else CELL_SOLID

    def close(self) -> None:
        pass


class FakeBotClient:
    def __init__(self, rcon: FakeRcon, n_bots: int = 32) -> None:
        self.rcon = rcon
        self.names = [f"bot_{i}" for i in range(n_bots)]
        self.bots: dict[int, MockParkourEnv] = {}
        self.kill_next_step: set[int] = set()

    def wait_ready(self, n: int, timeout: float = 120) -> list[str]:
        assert n <= len(self.names)
        return self.names[:n]

    def _state(self, b: MockParkourEnv, alive: bool = True) -> dict:
        return {"pos": b.pos.tolist(), "vel": b.vel.tolist(), "on_ground": bool(b.on_ground), "alive": alive, "spawns": 1}

    def reset(self, bots: list[dict]) -> list[dict]:
        out = []
        for item in bots:
            b = MockParkourEnv.__new__(MockParkourEnv)
            b.course = self.rcon  # physics only calls course.cell_at
            b.pos = np.array(item["pos"], dtype=np.float64)
            b.vel = np.zeros(3)
            b.yaw = item["yaw"]
            b.on_ground = b._footprint_solid(b.pos[0], b.pos[1] - 1, b.pos[2])
            self.bots[item["id"]] = b
            out.append(self._state(b))
        return out

    def step(self, cmds: list[dict]) -> list[list[dict]]:
        out = []
        for c in cmds:
            b = self.bots[c["id"]]
            if c["id"] in self.kill_next_step:
                self.kill_next_step.discard(c["id"])
                out.append([{"pos": None, "vel": None, "on_ground": False, "alive": False, "spawns": 1}])
                continue
            b.yaw = c["yaw"]
            ticks = []
            for t in range(TICKS_PER_ACTION):
                b._tick(c["forward"], c["sprint"], c["jump"] and t == 0)
                ticks.append(self._state(b))
            out.append(ticks)
        return out

    def close(self) -> None:
        pass
