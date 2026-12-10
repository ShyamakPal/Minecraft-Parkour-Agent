"""Connection settings for the real backend, read from environment variables.

    PARKOUR_WS_URL          bot server WebSocket   (default ws://localhost:8765)
    PARKOUR_RCON_HOST       Paper server host       (default localhost)
    PARKOUR_RCON_PORT       RCON port               (default: rcon.port in server.properties, else 25575)
    PARKOUR_RCON_PASSWORD   RCON password           (default: rcon.password in server.properties)
    PARKOUR_SERVER_DIR      folder with server.properties (default: the first server/ folder
                            found in the repo or a parent folder, so a git worktree finds
                            the main checkout's server)
    PARKOUR_ATLAS_ORIGIN    "x,y,z" corner where courses are built (default 1000,100,1000)
    PARKOUR_FREEZE_TICKS    1/0: run /tick freeze so lava doesn't flow (default 1).
                            Players are not frozen, so bots move normally.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_server_dir() -> Path | None:
    env = os.environ.get("PARKOUR_SERVER_DIR")
    if env:
        return Path(env).expanduser()
    for d in [REPO_ROOT, *REPO_ROOT.parents]:
        if (d / "server" / "server.properties").exists():
            return d / "server"
    return None


def read_properties(path: Path) -> dict[str, str]:
    props = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    return props


@dataclass
class MCConfig:
    ws_url: str = "ws://localhost:8765"
    rcon_host: str = "localhost"
    rcon_port: int = 25575
    rcon_password: str = ""
    atlas_origin: tuple[int, int, int] = (1000, 100, 1000)
    freeze_ticks: bool = True

    @classmethod
    def from_env(cls) -> "MCConfig":
        props: dict[str, str] = {}
        server_dir = find_server_dir()
        if server_dir and (server_dir / "server.properties").exists():
            props = read_properties(server_dir / "server.properties")
        password = os.environ.get("PARKOUR_RCON_PASSWORD", props.get("rcon.password", ""))
        if not password:
            raise RuntimeError(
                "No RCON password: set PARKOUR_RCON_PASSWORD, or PARKOUR_SERVER_DIR to the folder "
                "with server.properties (enable-rcon=true, rcon.password=...)."
            )
        origin = os.environ.get("PARKOUR_ATLAS_ORIGIN")
        return cls(
            ws_url=os.environ.get("PARKOUR_WS_URL", cls.ws_url),
            rcon_host=os.environ.get("PARKOUR_RCON_HOST", cls.rcon_host),
            rcon_port=int(os.environ.get("PARKOUR_RCON_PORT", props.get("rcon.port", cls.rcon_port))),
            rcon_password=password,
            atlas_origin=tuple(int(v) for v in origin.split(",")) if origin else cls.atlas_origin,
            freeze_ticks=os.environ.get("PARKOUR_FREEZE_TICKS", "1") != "0",
        )
