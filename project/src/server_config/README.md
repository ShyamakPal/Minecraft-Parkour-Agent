# Minecraft server setup (Paper 1.21.4)

The server itself (Paper jar, Mojang server code, worlds, logs) is not included: Mojang's EULA does not allow
redistributing it, and it is 300+ MB. These are the config files we changed; everything else is Paper's default.

1. Install Java 21 and download Paper 1.21.4 from https://papermc.io/downloads/paper into a folder `server/`
   at the repo root (any folder above `parkour_env/` works; the env searches upward for it).
2. Run it once (`java -jar paper.jar --nogui`), set `eula=true` in `eula.txt` (accepting Mojang's EULA).
3. Copy `server.properties` and `bukkit.yml` from this folder into `server/`, and set `rcon.password` to a
   password of your own (the env reads it from there, or from `PARKOUR_RCON_PASSWORD`).
4. Delete `server/world*` so the void world is generated, then start the server:
   `cd server && java -Xms2G -Xmx4G -jar paper.jar --nogui`.

What we changed from the defaults, and why:
- `online-mode=false`: Mineflayer bots join without Microsoft accounts.
- `enable-rcon=true`, `rcon.password`: the env builds courses, teleports bots and sets game rules over RCON.
- `level-type=flat` with a void `generator-settings`, `generate-structures=false`: an empty world, so only our
  courses exist and falling off means falling into the void.
- `difficulty=peaceful`, `spawn-monsters=false`: nothing but the course can end an episode.
- `max-players=64`: room for 2 runs of 16 bots plus evaluation bots.
- `allow-flight=true`: the server does not kick bots for movement it thinks is flying.
- `spawn-protection=0`: bots and RCON can build at spawn.
- `view-distance=4`, `simulation-distance=4`, `sync-chunk-writes=false`: less server work per tick.
- `bukkit.yml` `connection-throttle: -1`: 16 bots can log in at once without being throttled.

Game rules (no daylight or weather cycle, no mob spawning, no fall damage, instant respawn) and the bots' fire
resistance are set by the env at startup over RCON (`parkour_env/rcon.py`), so they need no file.
