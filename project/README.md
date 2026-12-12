# Minecraft Parkour Agent (CS 175): project files

PPO and DQN agents (Stable-Baselines3) trained to run parkour courses in real Minecraft (Paper 1.21.4 server,
Mineflayer bots), compared with random and rule-based baselines on 3 training and 3 unseen test courses.
Run `project.ipynb` from this folder (Python 3.12, `pip install -r src/requirements.txt`, plus Jupyter); it needs
no Minecraft server and runs in under a minute.

## Top level
- `README.md`: this file, one line per file in project/.
- `project.ipynb`: demo notebook: courses, observations, loads the trained models and runs them in our simulator, and reproduces the Minecraft results from data/.
- `project.html`: the notebook with all cell outputs, saved as HTML.

## data/ (4.6 MB in total)
- `data/models/ppo_model.zip`: final PPO model (Stable-Baselines3), 802,816 steps of training in Minecraft.
- `data/models/ppo_vecnormalize.pkl`: PPO's observation-normalization statistics, needed to run the PPO model.
- `data/models/dqn_model.zip`: final DQN model (Stable-Baselines3), 800,000 steps of training in Minecraft.
- `data/eval.csv`: final Minecraft evaluation, one row per agent and course (100 episodes each): success rate, returns, steps to goal, failure types.
- `data/eval_episodes.csv`: the same evaluation, one row per episode (2,400 episodes).
- `data/checkpoint_eval.csv`: Minecraft evaluation of PPO and DQN checkpoints at 50k, 150k, ..., 750k training steps (20 episodes per course) plus the final models (100 episodes per course).
- `data/training_curves.csv`: sample of the training logs: every 100th episode, with steps so far and success / return / length over the last 100 episodes.
- `data/training_summary.csv`: per run: steps, wall-clock hours, steps per second, episodes, final and best success, steps to reach 50% and 80% success.

## src/ (all code we wrote)
Environment (`src/parkour_env/`):
- `src/parkour_env/__init__.py`: package marker.
- `src/parkour_env/spec.py`: the shared spec: actions, 145-number observation layout, grid size, reward constants.
- `src/parkour_env/courses.py`: loads course JSON files into block sets (stone, lava, goal, checkpoints).
- `src/parkour_env/obs.py`: builds the observation vector (5x5x5 block grid in the agent's frame plus velocity, targets, flags).
- `src/parkour_env/reward.py`: reward: goal +100, fail -50, -0.1 per step, plus potential-based progress along the checkpoint path.
- `src/parkour_env/events.py`: decides goal / lava / fall, shared by the simulator and the Minecraft env.
- `src/parkour_env/vec_env.py`: ParkourVecEnv, the Stable-Baselines3 VecEnv that drives N Mineflayer bots in real Minecraft.
- `src/parkour_env/atlas.py`: builds K copies of every course in the world and hands each bot a free copy.
- `src/parkour_env/rcon.py`: server console commands over RCON (build courses, teleport, game rules).
- `src/parkour_env/bot_client.py`: Python WebSocket client for the bot server.
- `src/parkour_env/mc_config.py`: connection settings for the Minecraft backend, read from environment variables.
- `src/parkour_env/mock_env.py`: fast pure-Python simulator of the same courses with Minecraft's movement constants, used for development and in the notebook.
- `src/parkour_env/make_env.py`: one function that creates the simulator or the Minecraft env with logging.

Agents (`src/agents/`):
- `src/agents/__init__.py`: package marker.
- `src/agents/train_sb3.py`: trains PPO or DQN from a YAML config, with checkpoints, logs and resume.
- `src/agents/baselines.py`: random agent and hand-written rule-based agent.
- `src/agents/evaluation.py`: runs a policy for N episodes on a course and returns success rate, returns and failure types.

Scripts (`src/scripts/`):
- `src/scripts/__init__.py`: package marker.
- `src/scripts/evaluate.py`: evaluates all agents (and checkpoints) on the train and test courses, writes the eval CSVs.
- `src/scripts/plot.py`: makes every figure and table in the report and presentation.
- `src/scripts/mc_check.py`: step-by-step checks that the Minecraft backend works (movement, yaw, timing).
- `src/scripts/build_submission.py`: rebuilds data/, runs this notebook, exports project.html and makes project.zip.

Tests (`src/tests/`):
- `src/tests/__init__.py`: package marker.
- `src/tests/test_core.py`: unit tests for the spec, observations, rewards, courses, simulator and baselines.
- `src/tests/test_vec_env.py`: tests ParkourVecEnv against fake Minecraft and bot servers.
- `src/tests/fake_mc.py`: fake RCON and bot servers for those tests.

Courses and configs:
- `src/courses/handbuilt/train_1.json`: training course 1: straight line with gaps of 1, 2 and 3 blocks.
- `src/courses/handbuilt/train_2.json`: training course 2: two 1-block step-ups, then a 2-block gap.
- `src/courses/handbuilt/train_3.json`: training course 3: lava gap, 90-degree turn, second lava gap.
- `src/courses/handbuilt/test_1.json`: test course 1 (never seen in training): gaps of 2 and 3, then a gap onto a higher block.
- `src/courses/handbuilt/test_2.json`: test course 2 (never seen in training): step-ups with a lava gap and a 3-block gap.
- `src/courses/handbuilt/test_3.json`: test course 3 (never seen in training): platforms stepping diagonally over lava.
- `src/configs/ppo.yaml`: PPO hyperparameters and training length used for the final run.
- `src/configs/dqn.yaml`: DQN hyperparameters and training length used for the final run.

Minecraft bot server (Node.js, `src/bot_server/`):
- `src/bot_server/index.js`: runs N Mineflayer bots and takes movement commands from Python over WebSocket.
- `src/bot_server/package.json`: Node dependencies (mineflayer, prismarine-viewer, vec3, ws).
- `src/bot_server/package-lock.json`: exact versions of those dependencies.

Minecraft server config (`src/server_config/`; the server itself is not included, see its README):
- `src/server_config/README.md`: how to set up the Paper 1.21.4 server and why each setting was changed.
- `src/server_config/server.properties`: our server settings (void world, RCON, offline bots), RCON password removed.
- `src/server_config/bukkit.yml`: Bukkit settings, with the login throttle turned off so 16 bots can join at once.

Other:
- `src/requirements.txt`: Python packages and versions.
- `src/pytest.ini`: pytest settings.
- `src/README_repo.md`: our repository README: design (observation, actions, reward, courses), setup, and the commands for training and evaluation in Minecraft. The `runs/` (78 MB of checkpoints and logs) and `results/` folders it mentions are in our git repository, not in this zip; data/ holds the parts the notebook needs.
