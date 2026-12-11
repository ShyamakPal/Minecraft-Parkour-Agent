# Results (real Minecraft, Paper 1.21.4, 16 Mineflayer bots per run)

Training: PPO and DQN, 800k environment steps each, seed 0, on train_1-3 (`runs/`).
Evaluation: 100 episodes per course and agent (greedy policies); checkpoint curve: 20 episodes per course
every 100k steps, plus the final models. test_1-3 were never seen in training.

| file | what it shows | presentation section | report section |
|---|---|---|---|
| system_diagram.png | how SB3, the env, the bot server and Minecraft connect | Research & development process | 4 Technical approach |
| course_maps.png | top-down map of all 6 courses (train / test) | Project overview | 3 Data sets |
| training_summary.md | wall time, steps/s, episodes, steps to reach 50% / 80% success | R&D process (challenges), Results | 5 Experiments |
| learning_curves.png | training success, return, episode length vs steps | Results and analysis | 5 Experiments |
| learning_per_course.png | training success on each course vs steps | Results and analysis | 5 Experiments |
| outcomes_over_training.png | share of goal / lava / fall / timeout over training | Results, Reflection (unexpected findings) | 5 Experiments, 6 Discussion |
| success_overall.png | headline: success on train vs unseen test courses per agent | Results (main slide), Conclusion | 1 Introduction, 5 Experiments |
| success_by_course.png | success per course and agent, with standard errors | Results and analysis | 5 Experiments |
| eval_table.md | agent x split: success, return, steps to goal, fail, timeout | Results and analysis | 5 Experiments (main table) |
| steps_to_goal.png | steps needed when successful | Results and analysis | 5 Experiments |
| failure_breakdown.png | how evaluation episodes end, per agent and split | Results, Reflection | 6 Discussion |
| generalization.png | train vs test success at each checkpoint | Results, Innovation & impact | 5 Experiments, 6 Discussion |
| eval.csv / eval_episodes.csv | every number above, per course and per episode | - | Appendix |

Key numbers (success rate, train / test courses): random 0% / 0%, rule-based 73% / 52%,
PPO 95% / 50%, DQN 97% / 24%. PPO reached 50% training success after 73k steps, DQN after 264k.
Every agent scored 0% on test_3 (diagonal layout no training course has); DQN mostly stands
still on unseen courses (74% of test episodes time out).

Regenerate everything:
    python -m scripts.plot all --runs runs/ppo_minecraft_seed0 runs/dqn_minecraft_seed0 \
        --eval results/eval.csv \
        --checkpoints results/checkpoints_ppo/eval.csv results/checkpoints_dqn/eval.csv results/eval.csv
