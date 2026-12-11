# Minecraft-Parkour-Agent

CS 175: DQN and PPO agents that run parkour courses in real Minecraft (Paper 1.21.4
server + Mineflayer bots), tested on courses they never trained on.
The full design is in [PLAN.md](PLAN.md).

## Setup

See PLAN.md §6 for the Minecraft side (Paper server, Node, Java). For the Python side:

```bash
conda create -n parkour python=3.12 -y && conda activate parkour
pip install -r requirements.txt
pytest -q
```

## Working before the bot server is ready: the mock env

`parkour_env/mock_env.py` is a fast pure-Python stand-in for the real backend. It uses
the same course JSONs, `obs.py`, `reward.py`, 7 actions and 145-dim observation, with
movement physics close to vanilla (jump 0.42, gravity 0.08, sprint-jump boost 0.2).
SB3 sees it through the same `make_vec_env()` call, so every script below also works with
`--backend minecraft` (see "Running in real Minecraft"). Use it to debug agents and
eval; final numbers come from Minecraft.

```bash
python -m agents.train_sb3 --config configs/ppo.yaml --seed 0
python -m scripts.evaluate --agents random rule_based ppo=runs/ppo_mock_seed0
python -m scripts.plot curves runs/ppo_mock_seed*
python -m scripts.plot eval results/eval.csv
```

A 1M-step PPO run takes about 5 minutes on a laptop CPU in the mock env.
Override config values from the command line: `--set total_timesteps=200000 n_envs=8`.

## Running in real Minecraft

One-time server setup is in PLAN.md §5–6 (Paper 1.21.4 in `server/`, `online-mode=false`,
RCON on, `connection-throttle: -1` in bukkit.yml). Then, each session:

```bash
# 1. Minecraft server
cd server && java -Xms2G -Xmx4G -jar paper.jar --nogui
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

The env reads the RCON password from `server/server.properties` (found from a git worktree
too), or from `PARKOUR_RCON_PASSWORD`; see `parkour_env/mc_config.py` for the other settings.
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

## The real run (PPO + DQN in parallel, ~2.6 h)

Tested 2026-12-10: two 16-bot runs side by side each keep ~84 env steps/s with no position
corrections, so 800k steps each take ~2.6 h. Use 6 terminal tabs (all from the repo root
unless noted, `conda activate parkour` in the Python ones):

```bash
# 1. Minecraft server
cd server && java -Xms2G -Xmx4G -jar paper.jar --nogui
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

`runs/` and `results/` are git-ignored: **copy them somewhere safe** (zip, Drive) once done.

## Layout

```
parkour_env/
  spec.py        locked obs/action/reward spec (PLAN.md §2): 7 actions, 145-dim obs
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
  reinforce.py   HW2 REINFORCE port                                                   (todo)
configs/         ppo.yaml, dqn.yaml (hyperparameters from PLAN.md §4)
courses/handbuilt/  train_1..3.json, test_1..3.json
scripts/         evaluate.py, plot.py, mc_check.py (Minecraft smoke tests + steps/s)
bot_server/      index.js: N Mineflayer bots behind one WebSocket                     (Shyamak)
```

## Notes for the real backend

- `obs.py` expects yaw in degrees, vanilla convention (0 = +z, 90 = -x, turning right
  increases yaw). Convert Mineflayer's yaw in the VecEnv. See the top of `spec.py`.
- `build_obs()` needs `cell_at(x, y, z)` returning AIR/SOLID/HAZARD/GOAL for the block at a
  point (course-local coordinates). The bot server can send the blocks around each bot,
  or the VecEnv can look them up from the course JSON since courses don't change.
- Infos must include `event` (`none`/`goal`/`fail`/`timeout`) and, at episode end,
  `is_success`, so SB3 logs `rollout/success_rate` and the evaluator can count wins.
- The six course JSONs are **drafts** that pass in the mock physics (the rule-based
  agent clears them). They still need to be jumped by hand in real Minecraft.
