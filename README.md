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
the same course JSONs, `obs.py`, `reward.py`, 8 actions and 146-dim observation, with
movement physics close to vanilla (jump 0.42, gravity 0.08, sprint-jump boost 0.2).
SB3 sees it through the same `make_vec_env()` call, so every script below works with
`--backend minecraft` once `parkour_env/vec_env.py` exists. Use it to debug agents and
eval; final numbers come from Minecraft.

```bash
python -m agents.train_sb3 --config configs/ppo.yaml --seed 0
python -m scripts.evaluate --agents random rule_based ppo=runs/ppo_mock_seed0
python -m scripts.plot curves runs/ppo_mock_seed*
python -m scripts.plot eval results/eval.csv
```

A 1M-step PPO run takes about 5 minutes on a laptop CPU in the mock env.
Override config values from the command line: `--set total_timesteps=200000 n_envs=8`.

## Layout

```
parkour_env/
  spec.py        locked obs/action/reward spec (PLAN.md §2): 8 actions, 146-dim obs
  obs.py         build_obs(): 5x5x5 grid, checkpoint/goal/velocity in agent frame, ...  (Matthew)
  reward.py      potential-based reward along the checkpoint path                     (Matthew)
  courses.py     course JSON loader
  mock_env.py    stand-in env for development
  make_env.py    make_vec_env(backend, courses, n_envs, seed)
  vec_env.py     ParkourVecEnv over the bot server                                    (Shyamak, todo)
agents/
  train_sb3.py   SB3 PPO / DQN from configs/*.yaml                                    (Jack / Matthew)
  baselines.py   random, rule-based                                                   (Jack)
  evaluation.py  success rate, discounted return, steps to goal                       (Jack)
  reinforce.py   HW2 REINFORCE port                                                   (todo)
configs/         ppo.yaml, dqn.yaml (hyperparameters from PLAN.md §4)
courses/handbuilt/  train_1..3.json, test_1..3.json
scripts/         evaluate.py, plot.py
bot_server/      Node/Mineflayer bot server                                           (Shyamak)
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
