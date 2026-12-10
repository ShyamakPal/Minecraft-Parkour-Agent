# Before the real training runs

Running list of changes and checks to do before the full Minecraft runs.
Tick items off as they land.

## To change

- [ ] **Drop the JUMP_IN_PLACE action (action 7).** Agreed 2026-12-09, after the smoke run.
  Forward+jump (3) and sprint+jump (4) cover it; it mostly wastes exploration.
  - Spec change in `parkour_env/spec.py`: 8 → 7 actions, so obs 146 → 145 (prev-action one-hot).
  - Update `tests/test_core.py` (asserts `OBS_DIM == 146`). Baselines and mock env read the spec.
  - Breaks any model trained on the old spec, so tell Jack and Matthew first.
- [ ] **Commit + push the reset fixes** (uncommitted on main): each bot keeps its own copy
  column, course chunks stay force-loaded, resets check the bot really is at the start and
  retry, idle bots get parked on the spawn platform.

## To check

- [ ] **Jump every hand-built course yourself in real Minecraft.** The rule-based agent clears
  train courses only 50–75% in Minecraft (≈100% in the mock), so some jumps may be off.
- [ ] **Decide on the lava-edge rule:** standing with your centre over lava counts as a fail
  (same as the mock), even if the player isn't touching lava. Keep or loosen?
- [ ] **Throughput:** 16 bots ≈ 90 env steps/s (1M steps ≈ 3 h). Benchmark 32 bots
  (`python -m scripts.mc_check bench --n-envs 32`, bot server with `--bots 32`); if it's
  about 2× faster, set `n_envs: 32` in `configs/ppo.yaml` and `configs/dqn.yaml`
  (and DQN `gradient_steps` to `n_envs // 4`).
- [ ] **Run budget:** decide steps × seeds × algorithms, and split runs across machines
  (each person needs their own Paper server + bot server).

## Notes from the smoke run (2026-12-09)

PPO, 20k steps, 16 bots, train_1–3: ran cleanly at ~90 steps/s, no errors.
Episode length rose 14.6 → ~18–21, mean reward −48 → −44, first successes (2%).
Too short to say it learns; the pipeline works end to end.
Resets are ~40% of wall time while episodes are short; that share drops as episodes get longer.
