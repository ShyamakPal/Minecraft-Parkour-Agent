# Minecraft-Parkour-Agent

CS 175: DQN and PPO agents that run parkour courses in real Minecraft (Paper 1.21.4
server + Mineflayer bots), tested on courses they never trained on.
```
project.zip        the Canvas submission (built from project/)
README.md          this file
project/
  README.md        what each submitted file is
  project.ipynb    demo notebook (+ project.html with its outputs)
  data/            models and result CSVs the notebook loads (< 5 MB)
  src/             all code; also runs/ (trained models, logs) and results/ (figures, tables), not zipped
```

Results, figures and tables are in [project/src/results/](project/src/results/README.md); the trained runs are
in `project/src/runs/`. **Run every command below from `project/src/`.**

## Setup

```bash
cd project/src
conda create -n parkour python=3.12 -y && conda activate parkour
pip install -r requirements.txt
pytest -q
cd bot_server && npm ci        # Node >= 18
```

The Minecraft side also needs Java 21, a Paper 1.21.4 server in `server/` at the repo root (git-ignored; set up as in
[server_config/README.md](project/src/server_config/README.md)) and, to watch, a Minecraft 1.21.4 client
(Multiplayer, Direct Connect `localhost`).

## Design

```
Python (SB3 PPO / DQN)                       Node (bot_server/index.js)
ParkourVecEnv: obs, reward, termination  <-- WebSocket, 1 message per step -->  N Mineflayer bots
      |  RCON: build courses, teleport, gamerules                                    |  Minecraft protocol
      v                                                                              v
                     Paper 1.21.4 server: void world with every course built K times
```

- **Parallel bots.** Mineflayer logs headless bots into a local Paper server. Python sends one
  action per bot in a single WebSocket message; each bot holds its keys for 2 game ticks and the
  server replies with every bot's position, velocity and state. SB3 sees N parallel environments
  (16 in our runs, ~105-115 env steps/s). Movement is simulated client-side by Mineflayer's
  `prismarine-physics` (a port of vanilla physics) and applied by the real server; blocks, lava,
  collisions and teleports are all real.
- **Course atlas** (`atlas.py`). Every course is built K times in a grid at startup. On reset a
  bot takes a free copy of its course and is teleported to the start; nothing is rebuilt.
- **Episodes.** Goal: feet on the goal block. Fail: touching lava, or feet below the course's
  `fail_y`. Timeout: 300 steps, reported as truncation (not termination) so SB3 bootstraps it.
- **Observation** (145 floats, `spec.py` / `obs.py`): a 5x5x5 block grid in the agent's frame
  with the player at the middle of the back face (2 blocks left/right, 2 below the feet to 1
  above the head, its own column plus 4 ahead; air 0, solid 1, lava -1, goal 2), the next
  checkpoint and the goal relative to the agent (/10), velocity, on-ground and sprinting flags,
  position inside the current block (for jump timing), and the previous action one-hot. Seeing 4
  blocks ahead is why course gaps are at most 3 blocks, also the sprint-jump limit.
- **Actions** (Discrete 7, each held 2 ticks): noop, forward, sprint, forward-jump, sprint-jump,
  turn left 45, turn right 45. Noop is the only way to slow down before an edge.
- **Reward** (`reward.py`): +100 goal, -50 lava/fall, -0.1 per step, plus potential-based
  shaping `gamma * phi(s') - phi(s)` with `phi = -(distance to the goal along the checkpoint path)`.
  The path distance keeps the shaping from pointing off a ledge on courses that turn, and
  potential-based shaping leaves the optimal policy unchanged (Ng et al., 1999). PPO uses
  `VecNormalize` (observations and rewards); DQN divides rewards by 10.
- **Courses** (`courses/handbuilt/`, format in `courses.py`): 3 training and 3 test courses
  built from block ranges; the test courses are never used in training.
- **Hyperparameters** are in `configs/ppo.yaml` and `configs/dqn.yaml`. Training runs on CPU.

## The simulator (mock env)

`parkour_env/mock_env.py` is a fast pure-Python stand-in for the real backend. It uses
the same course JSONs, `obs.py`, `reward.py`, 7 actions and 145-dim observation, with
movement physics close to vanilla (jump 0.42, gravity 0.08, sprint-jump boost 0.2).
SB3 sees it through the same `make_vec_env()` call, so every script below also works with
`--backend minecraft` (see "Running in real Minecraft"). We used it to debug agents and
evaluation; it is also what `project/project.ipynb` runs the trained models in. All
reported numbers come from Minecraft.

```bash
python -m agents.train_sb3 --config configs/ppo.yaml --seed 0
python -m scripts.evaluate --agents random rule_based ppo=runs/ppo_mock_seed0
python -m scripts.plot curves runs/ppo_mock_seed*
python -m scripts.plot eval results/eval.csv
```

A 1M-step PPO run takes about 5 minutes on a laptop CPU in the mock env.
Override config values from the command line: `--set total_timesteps=200000 n_envs=8`.

## Running in real Minecraft

One-time server setup is in [server_config/README.md](project/src/server_config/README.md) (Paper 1.21.4
in `server/` at the repo root, `online-mode=false`, RCON on, `connection-throttle: -1` in bukkit.yml). Then, each session:

```bash
# 1. Minecraft server
cd ../../server && java -Xms2G -Xmx4G -jar paper.jar --nogui
# 2. bot server (another terminal); --bots must be >= n_envs
cd bot_server && npm ci && node index.js --bots 16
# 3. checks, in order
python -m scripts.mc_check yaw                           # forward moves the right way at 0/45/90 deg
python -m scripts.mc_check rule --course train_1,train_2,train_3 --n-envs 4
python -m scripts.mc_check bench --n-envs 16             # env steps/s
# 4. the usual scripts with --backend minecraft
python -m agents.train_sb3 --config configs/ppo.yaml --backend minecraft --seed 0
python -m scripts.evaluate --backend minecraft --agents rule_based
```

The env reads the RCON password from `server/server.properties`, or from `PARKOUR_RCON_PASSWORD`; see `parkour_env/mc_config.py` for the other settings.
On startup it sets gamerules, runs `/tick freeze` (stops lava flowing; players still move),
builds every course `n_envs` times starting at (1000, 100, 1000), and ops the bots, puts them in
adventure mode on a no-collision team, and gives them fire resistance. Join with a 1.21.4
client at `localhost` and `/tp 1000 110 1000` in spectator mode to watch.

Run one training/eval process per bot server: two processes on the same bots or
the same atlas area would teleport each other's bots. To run two at once (e.g. PPO and DQN),
start a second bot server with its own bot names and port, and point the second process at it
and at its own part of the world:

```bash
node index.js --bots 16 --prefix dqn_ --ws-port 8766
PARKOUR_WS_URL=ws://localhost:8766 PARKOUR_ATLAS_ORIGIN=1000,100,3000 python -m ...
```

## The real run (PPO + DQN in parallel, ~2 h)

Two 16-bot runs side by side each kept ~105-115 env steps/s with no position corrections, so
800k steps took 2.1 h (PPO) and 1.9 h (DQN). Use 6 terminal tabs (all from `project/src/`
unless noted, `conda activate parkour` in the Python ones):

```bash
# 1. Minecraft server
cd ../../server && java -Xms2G -Xmx4G -jar paper.jar --nogui
# 2. bot server for PPO
cd bot_server && node index.js --bots 16
# 3. bot server for DQN
cd bot_server && node index.js --bots 16 --prefix dqn_ --ws-port 8766
# 4. PPO
python -m agents.train_sb3 --config configs/ppo.yaml --backend minecraft --seed 0
# 5. DQN (its own bots and its own part of the world)
PARKOUR_WS_URL=ws://localhost:8766 PARKOUR_ATLAS_ORIGIN=1000,100,3000 \
    python -m agents.train_sb3 --config configs/dqn.yaml --backend minecraft --seed 0
# 6. watch: tensorboard --logdir runs   (or /tp 1000 110 1000 in spectator mode)
```

**If a run crashes or you stop it,** `model.zip` is still saved. Continue it from the newest
checkpoint (saved every 50k steps) with the same command plus `--resume runs/<run name>`; the
rest is logged into `runs/<run name>/resume1/` and the plots merge it automatically.

**What each run saves** (`runs/ppo_minecraft_seed0/`, `runs/dqn_minecraft_seed0/`):
`model.zip`, `vecnormalize.pkl` (PPO), `checkpoints/` (every 50k steps), `progress.csv`
(100-episode rolling success / return / length, losses, fps per update), `monitor.csv` (every
episode: return, steps, seconds, success, course, goal/fail/timeout, lava/fall),
`run_info.json` (status, wall time, fps, git commit), `config.yaml`, tensorboard events.

**After training** (training stopped; the bot servers can stay up):

```bash
# final models + baselines, 100 episodes on each of the 6 courses (~30-45 min)
python -m scripts.evaluate --backend minecraft --n-envs 16 \
    --agents random rule_based ppo=runs/ppo_minecraft_seed0 dqn=runs/dqn_minecraft_seed0
# generalization curve: checkpoints every 100k steps, 20 episodes per course.
# PPO and DQN in parallel on the two bot servers (~30 min)
python -m scripts.evaluate --backend minecraft --n-envs 16 --checkpoints runs/ppo_minecraft_seed0 \
    --every 100000 --episodes 20 --out-dir results/checkpoints_ppo
PARKOUR_WS_URL=ws://localhost:8766 PARKOUR_ATLAS_ORIGIN=1000,100,3000 \
    python -m scripts.evaluate --backend minecraft --n-envs 16 --checkpoints runs/dqn_minecraft_seed0 \
    --every 100000 --episodes 20 --out-dir results/checkpoints_dqn
# all figures + the results table
python -m scripts.plot all --runs runs/ppo_minecraft_seed0 runs/dqn_minecraft_seed0 \
    --eval results/eval.csv --checkpoints results/checkpoints_ppo/eval.csv results/checkpoints_dqn/eval.csv results/eval.csv
```

`runs/` and `results/` are git-ignored; the final runs and results were added with `git add -f`.

**Rebuild the submission** (`project/data/`, the notebook's outputs, `project.html`, `project.zip`):
`python -m scripts.build_submission`.

## Code layout (`project/src/`)

```
parkour_env/
  spec.py        obs/action/reward spec shared by everything: 7 actions, 145-dim obs
  obs.py         build_obs(): 5x5x5 grid, checkpoint/goal/velocity in agent frame, ...  (Matthew)
  reward.py      potential-based reward along the checkpoint path                     (Matthew)
  courses.py     course JSON loader
  mock_env.py    stand-in env for development
  make_env.py    make_vec_env(backend, courses, n_envs, seed)
  vec_env.py     ParkourVecEnv over the bot server                                    (Shyamak)
  events.py      goal / fail checks shared by both backends
  atlas.py       builds K copies of each course and hands them out on reset
  rcon.py        server commands (gamerules, bot setup)
  bot_client.py  WebSocket client for bot_server/index.js
  mc_config.py   connection settings (env vars / server.properties)
agents/
  train_sb3.py   SB3 PPO / DQN from configs/*.yaml                                    (Jack / Matthew)
  baselines.py   random, rule-based                                                   (Jack)
  evaluation.py  success rate, discounted return, steps to goal                       (Jack)
configs/         ppo.yaml, dqn.yaml (hyperparameters of the final runs)
courses/handbuilt/  train_1..3.json, test_1..3.json
scripts/         evaluate.py, plot.py, mc_check.py (Minecraft smoke tests + steps/s)
bot_server/      index.js: N Mineflayer bots behind one WebSocket                     (Shyamak)
server_config/   our server.properties (RCON password removed), bukkit.yml, setup steps
results/         evaluation CSVs, figures and tables for the report (see results/README.md)
runs/            the final PPO and DQN runs: models, checkpoints, training logs
```
