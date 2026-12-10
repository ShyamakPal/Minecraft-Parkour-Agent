"""Server console commands over RCON: gamerules, bot setup, course building.

The env only uses RCON at startup (and to re-apply effects after a bot dies);
resets and steps go through the bot server.
"""

from __future__ import annotations

from mcrcon import MCRcon

BOT_TEAM = "parkour_bots"

# replies that mean the command did not run at all
_ERROR_MARKERS = (
    "Unknown or incomplete command",
    "Incorrect argument",
    "<--[HERE]",
    "not loaded",
    "Too many blocks",
    "Invalid",
    "Expected",
)

GAMERULES = {
    "doDaylightCycle": "false",
    "doWeatherCycle": "false",
    "doMobSpawning": "false",
    "fallDamage": "false",
    "doImmediateRespawn": "true",
    "randomTickSpeed": "0",
    "doFireTick": "false",
    "announceAdvancements": "false",
    "sendCommandFeedback": "false",
    "spawnRadius": "0",
}


class RconError(RuntimeError):
    pass


class Rcon:
    def __init__(self, host: str, port: int, password: str) -> None:
        self._r = MCRcon(host, password, port=port)
        try:
            self._r.connect()
        except Exception as e:  # noqa: BLE001
            raise RconError(
                f"could not connect to RCON at {host}:{port} ({e}). Is the server running with "
                "enable-rcon=true and the same rcon.password?"
            ) from e

    def cmd(self, command: str, check: bool = True) -> str:
        out = self._r.command(command)
        if check and any(m in out for m in _ERROR_MARKERS):
            raise RconError(f"{command!r} -> {out}")
        return out

    def run(self, commands, check: bool = True) -> None:
        for c in commands:
            self.cmd(c, check=check)

    def close(self) -> None:
        try:
            self._r.disconnect()
        except Exception:  # noqa: BLE001
            pass


def world_setup_commands(freeze_ticks: bool = True) -> list[str]:
    cmds = [f"gamerule {k} {v}" for k, v in GAMERULES.items()]
    if freeze_ticks:
        # stops lava/fluid flow and block updates; players (the bots) still move
        cmds.append("tick freeze")
    # a small platform at spawn so bots that (re)join don't fall into the void
    cmds += [
        "forceload add -16 -16 15 15",
        "fill -3 99 -3 3 99 3 minecraft:stone",
        "setworldspawn 0 100 0",
        "time set day",
        "weather clear",
    ]
    return cmds


def bot_setup_commands(names: list[str]) -> list[str]:
    cmds = [f"team add {BOT_TEAM}", f"team modify {BOT_TEAM} collisionRule never"]
    for n in names:
        cmds += [f"op {n}", f"team join {BOT_TEAM} {n}"]
        cmds += bot_respawn_commands(n)
    return cmds


def bot_respawn_commands(name: str) -> list[str]:
    """Things a death or reconnect undoes."""
    return [
        f"gamemode adventure {name}",
        f"effect give {name} minecraft:fire_resistance infinite 0 true",
    ]
