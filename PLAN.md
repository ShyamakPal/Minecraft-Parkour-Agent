# Minecraft Parkour Agent — Environment & Project Plan (v2)

_v1 2026-11-29 → v2 2026-11-30: 10-day timeline, 5×5×5 forward grid, library DQN/PPO + our HW2 REINFORCE, requirements.txt, optional MineDojo attempt._
_`extra/` is git-ignored (the PDFs have student IDs). Copy the parts teammates need into the README._

---

## 0. TL;DR

| Decision | Final call |
|---|---|
| Minecraft backend | **Real Minecraft 1.21.4 (Paper server) + 16–32 Mineflayer bots stepped in parallel** through one batched Gymnasium `VecEnv`. |
| Algorithms | **DQN + PPO from Stable-Baselines3** (the class focus; library versions are allowed). **REINFORCE, ported from our HW2 code**, as a from-scratch third algorithm. That gives a "REINFORCE → PPO" story that matches lectures 11–13. |
| State | relative goal / next checkpoint, velocity, onGround, sub-block position, and a **5×5×5 voxel grid with the player at the middle of the back face** (sees 4 blocks ahead) |
| Courses | Procedural training courses with a 4-stage curriculum + 3 hand-built train + **3 hand-built unseen test** |
| MineRL / MineDojo | **Optional, timeboxed attempt (≤ ½ day, day 7+)** on a Linux/Windows teammate machine. Useful for the "changes to original plan" slide either way. See §8. |
| Setup | `requirements.txt` (Python 3.12, verified) + `bot_server/package.json` (Node). See §6. |

### What is the "bot server"? (called "bot farm" in v1)
**Mineflayer** is a Node.js library that logs a *fake Minecraft player* (a bot, with no graphics window) into a Minecraft server and lets code press its keys (forward / sprint / jump / turn) and read its exact position, velocity and the blocks around it.

`bot_server/` will be a small Node.js program that:
1. logs **N bots** into our local Paper server (bot_0 … bot_31),
2. opens a WebSocket so Python can send `step([action_0 … action_N])` in **one message**,
3. applies each bot's action for 2 game ticks, then replies with every bot's state.

Python wraps this as a Gymnasium/SB3 `VecEnv`, so SB3 sees **N parallel environments**. One bot gives ~10 steps/s, which is too slow. 32 bots should give ~250–320 steps/s (to be measured on day 1–2), which is about 1M steps per hour. Everything runs in real Minecraft. You can join the same server with your normal client and watch all the bots run.

---

## 1. Architecture

```
Python (conda env "parkour", 3.12)            Node (bot_server/)
┌───────────────────────────────┐  WebSocket  ┌──────────────────────────┐
│ SB3 DQN / PPO, HW2 REINFORCE   │◄──────────►│ N mineflayer bots        │
│ ParkourVecEnv (SB3 VecEnv)     │ 1 msg/step │ hold keys 2 ticks,       │
│ obs.py (5×5×5 grid, features)  │            │ report pos/vel/blocks    │
│ reward.py, courses/, eval      │            └────────────┬─────────────┘
└──────────────┬────────────────┘                          │ MC protocol
               │ RCON: build courses, /tp resets, gamerules │
               ▼                                            ▼
        ┌────────────────────────────────────────────────────────┐
        │ Paper 1.21.4 server (Java 21), void world, "course atlas" │
        │ = every course × K copies, built once at startup        │
        └────────────────────────────────────────────────────────┘
                 ▲ you, in the real 1.21.4 client (spectator) — demo video
```

- **Course atlas:** every course is built once in a grid, with several copies. On `reset()` a bot takes a free copy of a sampled course and gets `/tp`'d to its start. Nothing is rebuilt during training.
- **Termination:** goal = feet on the goal block. Fail = touching lava, or y < course floor − 1. Timeout = 300 steps, and that is **truncation**, not termination (SB3 handles this via `TimeLimit.truncated` / `terminal_observation`. Set them correctly in the VecEnv's `infos`).
- **Honesty line for the report:** movement is client-side in Minecraft. Mineflayer simulates it with `prismarine-physics` (a port of vanilla client physics) and the real server applies it. Blocks, lava, collisions and teleports are all real-server.

### Repo layout
```
requirements.txt            # Python deps (done)
bot_server/                 # Node: package.json (done), index.js (todo, Shyamak)
parkour_env/                # vec_env.py, obs.py, reward.py, courses/, rcon.py
agents/                     # train_sb3.py (DQN/PPO), reinforce.py (HW2 port), baselines.py
scripts/                    # start_server.sh, evaluate.py, plot.py, record_demo.py
configs/                    # YAML hyperparams per run
courses/handbuilt/          # train_1..3.json, test_1..3.json
server/  runs/  checkpoints/   # git-ignored (done)
```

---

## 2. Observation / action / reward

### Observation (~145 floats)
| Feature | Size | Notes |
|---|---|---|
| **5×5×5 voxel grid, player at middle of the back face** | 125 | Axes in the **agent's facing frame**: lateral −2..+2, vertical −2..+2 (relative to feet: 2 below feet, block under feet, feet, head, above head), forward **0..+4** (0 = player's own column). Values: air 0, solid 1, hazard −1, goal 2 (or one-hot ×4 = 500 if the scalar coding learns poorly). Sample by rotating the cell centres by yaw and taking the nearest block, which works at 45°. |
| Vector to next checkpoint (agent frame) | 3 | dx, dy, dz / 10 |
| Vector to goal (agent frame) | 3 | helps on unseen courses |
| Velocity (agent frame) | 3 | |
| onGround, sprinting | 2 | |
| Sub-block position, forward & lateral | 2 | **Key for jump timing** (jump at the edge) |
| Previous action one-hot | 7 | |

**Grid consequence for courses:** forward 0..4 means the agent standing on the edge can see a landing block **at most 4 cells ahead, so 3-block gaps max**. That's also the reliable sprint-jump limit, so cap gaps at 3. Be ready for a slide question about it ("why not 4-block jumps?").

### Actions: Discrete(7), each held for 2 ticks
`0 noop · 1 forward · 2 sprint · 3 forward-jump · 4 sprint-jump · 5 turn-left 45° · 6 turn-right 45°`
(The slides list walk, jump, sprint, turn L/R, sprint-jump. Jump-in-place was dropped on 2026-12-09 because forward-jump and sprint-jump cover it. Noop stays because it is the only way to slow down before an edge.)

### Reward (divide by 10 before giving it to DQN, or use a `VecNormalize(norm_reward=True)` wrapper for PPO)
| Term | Value |
|---|---|
| Goal | +100 (terminal) |
| Lava / fall | −50 (terminal) |
| Progress | potential-based: `γ·Φ(s′) − Φ(s)`, `Φ = −(distance to goal along the checkpoint path)` |
| Step | −0.1 |

Path distance through checkpoints, not straight-line distance, so the shaping doesn't mislead on winding courses. Potential-based shaping keeps the optimal policy unchanged (Ng et al. 1999), which is a good line for the report.

---

## 3. Courses

**Format:** JSON (`start`, `start_yaw`, `goal`, `checkpoints`, `blocks: [{from,to,type}]`, `fail_y`). The builder sends `/fill` commands over RCON. If time allows, a small "capture" script reads a hand-built region back into JSON.

**Curriculum (procedural, seeded)**, cut down to 4 stages for 10 days:
| Stage | Content |
|---|---|
| 1 | Straight runway + 1-block gaps |
| 2 | 2–3 block gaps (needs sprint) |
| 3 | ±1 height changes, lava under gaps |
| 4 | 45°/90° turns between jumps, 1-wide platforms |
Move to the next stage when the success rate is >80% over the last 200 episodes, and keep 20% of samples from earlier stages. Training seeds 0–999; **procedural test seeds 10000+**.

**Hand-built (Shyamak):** 3 train + 3 test, matching the proposal. Make the test courses combine skills (e.g., turn + up-jump + lava) and be presentation-friendly. **Jump every course yourself first.**

**Experiments (in priority order, fitted to 10 days)**
1. DQN vs PPO vs REINFORCE vs random vs rule-based, on train and unseen test courses. (Core, from the proposal.)
2. Generalization: trained on the 3 fixed courses only vs on procedural + curriculum, both tested on the unseen courses.
3. *(If time allows)* one ablation, e.g., potential shaping on/off, or 3×3×3 vs 5×5×5 grid (that one ties back to the original proposal).

---

## 4. Algorithms & hyperparameters

Train on **CPU** (`device="cpu"`; small MLPs are faster there than on MPS). Use 3 seeds per algorithm if throughput allows, else 2. Report mean ± std.

### PPO (SB3), Jack
```python
PPO("MlpPolicy", vec_env, n_steps=256, batch_size=512, n_epochs=4,
    learning_rate=3e-4 (linear decay), gamma=0.99, gae_lambda=0.95,
    clip_range=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=dict(pi=[256,256], vf=[256,256])), device="cpu")
```
Wrap the env in `VecNormalize(norm_obs=True, norm_reward=True)` and save its statistics with the model. Budget: 1–3M steps. If the policy collapses onto one action, raise `ent_coef` to 0.02.

### DQN (SB3), Matthew
```python
DQN("MlpPolicy", vec_env, learning_rate=1e-4, buffer_size=200_000,
    learning_starts=10_000, batch_size=256, gamma=0.99,
    train_freq=1, gradient_steps=max(1, n_envs // 4),   # ~1 grad step per 4 env steps
    target_update_interval=2_000, exploration_fraction=0.25,
    exploration_final_eps=0.05, max_grad_norm=10,
    policy_kwargs=dict(net_arch=[256,256]), device="cpu")
```
SB3's DQN is the standard DQN (replay buffer + target network), exactly what the proposal describes. Scale rewards ÷10. Budget: 1–2M steps.

### REINFORCE (our HW2 code), Matthew/Jack, whoever is free
- Port the HW2 `Policy` + `reinforce()` to Gymnasium: `obs, info = env.reset()`, and `obs, r, terminated, truncated, info = env.step(a)`.
- Run it on the VecEnv by collecting **one full episode per bot per update** (N episodes per update instead of 1, which lowers variance at no cost).
- Keep the HW2 return standardization. Make h_size 128 (HW2: 64 was best for PixelCopter, but our observation is ~20× bigger). lr 1e-4 → try 3e-4. γ = 0.99.
- Expected result: it learns stage 1 and struggles later. That's fine and makes a good story: "high variance (as in HW2) → PPO's clipping + GAE fixes this" (lectures 11 → 12 → 13).

### Baselines, Jack
- **Random** (uniform).
- **Rule-based:** face the next checkpoint, sprint, and sprint-jump when the cell ahead at foot level is air/lava and you're within ~0.3 blocks of the edge. **Build this first.** It's the quickest test that the env works end to end.

### Evaluation, Jack
100 episodes per course, deterministic policy. Report success %, mean discounted return, steps-to-goal on successes, plus learning curves (success vs env steps) and one train/test table. Record videos from the real client for the slides.

---

## 5. Server & bot configuration

`server/server.properties`
```
online-mode=false
level-type=minecraft\:flat
generator-settings={"layers":[{"block":"minecraft:air","height":1}],"biome":"minecraft:the_void"}
generate-structures=false
spawn-protection=0
max-players=64
view-distance=4
simulation-distance=4
allow-flight=true
enable-rcon=true
rcon.port=25575
rcon.password=<pick one, local only>
difficulty=peaceful
spawn-monsters=false
sync-chunk-writes=false
```
- `bukkit.yml`: `connection-throttle: -1` (so 32 bots can log in quickly).
- If bots rubber-band: raise `moved-wrongly-threshold` / `moved-too-quickly-multiplier` in `spigot.yml`.
- Gamerules at startup (via RCON): `doDaylightCycle false`, `doWeatherCycle false`, `doMobSpawning false`, `fallDamage false`, `doImmediateRespawn true`, `randomTickSpeed 0`, `doFireTick false`, `announceAdvancements false`, `sendCommandFeedback false`. Give bots infinite `fire_resistance` and put them in adventure mode.
- Bot gotchas: after `/tp`, wait for mineflayer's `forcedMove` event + 1 tick before returning the reset observation. Log bots in ~300 ms apart. Auto-reconnect a bot if it gets kicked.
- **Version:** Mineflayer 4.39 lists 1.21.4 as a tested version. Use **1.21.4 for the server, the bots and your client**.

---

## 6. What YOU need to do (and teammates)

### Each person
```bash
git pull
conda create -n parkour python=3.12 -y && conda activate parkour
pip install -r requirements.txt        # verified on M-series Mac 2026-11-30
cd bot_server && npm ci                # needs Node ≥ 18 (`brew install node` / nodejs.org)
java -version                          # needs Java 21 (`brew install openjdk@21` / adoptium.net)
```
Shyamak's Mac: the `parkour` conda env already exists with everything installed, and Node/Java are already there.

### Server (each person who trains)
1. Download **Paper 1.21.4** from papermc.io → `server/paper.jar`.
2. `cd server && java -Xms2G -Xmx4G -jar paper.jar --nogui` once, set `eula=true`, apply the §5 config, delete `world/`, and start again.
3. In the server console: `op <your MC name>`.
4. Optional: put **WorldEdit** for Paper in `server/plugins/` for hand-building.

### Client
Launcher → Installations → New → **1.21.4** → Multiplayer → Direct Connect `localhost` → `/gamemode spectator`.

### Coordination
- Tell the TA about the backend change (MineRL/MineDojo → Mineflayer + Paper; still real Minecraft and Gymnasium).
- Ask teammates about their hardware. Every extra machine = more seeds in parallel. No GPU needed.
- Lock the obs/action spec (§2) on day 1. Everything depends on it.

---

## 7. 10-day schedule (Nov 30 → ~Dec 10)

| Day | Shyamak (env + courses) | Matthew (obs/reward, DQN) | Jack (PPO, baselines, eval) |
|---|---|---|---|
| **1–2** | Paper server up; `bot_server` with 1 bot: reset/step over WebSocket; **measure steps/s at 1/8/32 bots** | `obs.py` + `reward.py` as pure functions with unit tests on fake states | Random + rule-based agents against a stub env; eval script skeleton |
| **3–4** | `ParkourVecEnv` (SB3 VecEnv) with N bots; course JSON + RCON builder + atlas; procedural stages 1–2; 3 hand-built train courses | Plug obs/reward in; first SB3 DQN run on stage 1 | Rule-based clears stage 1–2 (env check); first SB3 PPO run |
| **5–7** | Stages 3–4 + curriculum sampler; 3 hand-built test courses; crash recovery / checkpointing; *(day 7, optional)* MineDojo spike | Full DQN runs (2–3 seeds); REINFORCE port | Full PPO runs (2–3 seeds); generalization runs (3-fixed vs procedural) |
| **8** | Record demo videos in the real client | Eval DQN/REINFORCE | Eval all (100 eps × each course); plots + tables |
| **9–10** | Slides + report (all) | ← | ← |

**Day-2 go/no-go:** with 32 bots you need ≥150 steps/s and a rule-based run that clears a 2-gap course. If you're below that: use fewer bots + action repeat 4, cut to 2 seeds, and drop experiment 3.

**Training budget sanity check:** at ~250 steps/s, 2M steps takes ~2.2 h. Two algorithms × 3 seeds × 2 conditions (fixed vs procedural) ≈ 12 runs ≈ 27 h on one machine. That's too much for one Mac in 3 days, so **split runs across teammates' machines**, or use 2 seeds / 1M steps for the generalization comparison.

---

## 8. Optional: trying MineRL / MineDojo

**Recommendation:** try **MineDojo** (not MineRL), **only after day 6 and only if the main pipeline works**, timeboxed to half a day.
- Why MineDojo: from memory (verify), its observations include a small **voxel grid around the agent and location stats (position/yaw)**. That's the closest match to the original proposal's 3×3×3-grid state. MineRL 1.0 is mostly pixels.
- Where: a **teammate's Linux or Windows x86 machine** (or Colab with a virtual display). On Apple Silicon it needs Java 8 (`brew install --cask zulu@8`) and an old Minecraft (1.11.2) whose graphics libraries often fail on arm64.
- How: a **separate** conda env (`python=3.9`, `pip install minedojo`, Java 8 on PATH). Never mix it into the `parkour` env.
- Goal: run the same rule-based or random agent on one simple course in MineDojo, and record steps/s and setup pain.
- **Payoff either way:** the presentation guideline explicitly asks to *"explain any adaptations or changes made to your original plan and why"*. A slide with "we tried MineDojo: X steps/s, Java 8 / 1.11.2 / arm64 issues → switched to Mineflayer: Y steps/s with 32 parallel bots" is strong evidence for that section.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| Throughput lower than estimated | Day-2 measurement; action repeat 4; more machines |
| Version mismatch | 1.21.4 everywhere; `package-lock.json` + pinned `requirements.txt` committed |
| Reset race conditions → bad first observation | wait for `forcedMove` + 1 tick; assert onGround |
| Reward hacking (hovering near the edge) | potential-based shaping only; watch videos early |
| Overfitting to 3 courses | procedural curriculum; held-out test courses and seeds |
| Long runs crash | bot auto-reconnect; SB3 `CheckpointCallback` every 50k steps; resume script |

## 10. Open questions
1. Exact presentation/report dates within the 10 days?
2. Teammates' hardware (decides how many runs can happen in parallel)?
3. Is anyone else comfortable with Node.js, as a backup for `bot_server`?
