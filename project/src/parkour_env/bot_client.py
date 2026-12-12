"""Python side of the bot server protocol (see bot_server/index.js)."""

from __future__ import annotations

import json

from websockets.sync.client import connect


class BotServerError(RuntimeError):
    pass


class BotClient:
    def __init__(self, url: str = "ws://localhost:8765", timeout: float = 60.0) -> None:
        try:
            self.ws = connect(url, max_size=None, compression=None, proxy=None, open_timeout=10)
        except OSError as e:
            raise BotServerError(
                f"could not reach the bot server at {url} ({e}). Start it with: node bot_server/index.js --bots N"
            ) from e
        self.timeout = timeout
        self._id = 0

    def call(self, cmd: str, recv_timeout: float | None = None, **kwargs) -> dict:
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "cmd": cmd, **kwargs}))
        resp = json.loads(self.ws.recv(timeout=recv_timeout or self.timeout))
        if resp.get("id") != self._id:
            raise BotServerError(f"reply out of order: {resp}")
        if not resp.get("ok"):
            raise BotServerError(f"{cmd}: {resp.get('error')}")
        return resp

    def info(self) -> dict:
        return self.call("info")

    def wait_ready(self, n: int, timeout: float = 120) -> list[str]:
        return self.call("wait_ready", recv_timeout=timeout + 10, n=n, timeout=timeout)["names"]

    def reset(self, bots: list[dict]) -> list[dict]:
        """bots: [{"id", "pos": [x,y,z] world, "yaw": vanilla degrees}] -> states"""
        return self.call("reset", recv_timeout=180, bots=bots)["states"]

    def step(self, bots: list[dict]) -> list[list[dict]]:
        """bots: [{"id", "forward", "sprint", "jump", "yaw"}] -> per bot, one state per tick"""
        return self.call("step", bots=bots)["ticks"]

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass
