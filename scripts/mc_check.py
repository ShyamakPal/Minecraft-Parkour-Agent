"""Checks for the real Minecraft backend, in the order to run them.

    python -m scripts.mc_check yaw                     # 1 bot: does "forward" move along forward_vec(yaw)?
    python -m scripts.mc_check rule --course train_1   # rule-based agent, success rate per course
    python -m scripts.mc_check bench --n-envs 32       # env steps/s with random actions (go/no-go: >=150)

Needs the Paper server running and `node bot_server/index.js --bots N` with N >= --n-envs.
Add --no-build to reuse courses built by an earlier run (faster startup).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from agents.baselines import RandomAgent, RuleBasedAgent
from parkour_env.obs import forward_vec
from parkour_env.spec import Action
from parkour_env.vec_env import ParkourVecEnv


def check_yaw(args) -> None:
    env = ParkourVecEnv([args.course], n_envs=1, seed=0, build=not args.no_build, start_noise=0.0)
    for turns in (0, 1, 2):  # start yaw, +45, +90
        env.reset()
        for _ in range(turns):
            env.step(np.array([Action.TURN_RIGHT]))
        start, yaw = env._pos[0].copy(), env._yaw[0]
        for _ in range(3):
            env.step(np.array([Action.FORWARD]))
        moved = env._pos[0] - start
        d = np.array([moved[0], moved[2]])
        cos = float(d @ forward_vec(yaw) / (np.linalg.norm(d) + 1e-9))
        status = "OK" if cos > 0.95 else "WRONG"
        print(f"yaw {yaw:5.1f}: moved ({moved[0]:+.2f}, {moved[2]:+.2f}), "
              f"cos to forward_vec = {cos:+.2f}  {status}  on_ground={env._on_ground[0]}")
    env.close()


def run_episodes(env, agent, episodes: int):
    obs = env.reset()
    results, t0, steps = [], time.time(), 0
    while len(results) < episodes:
        a, _ = agent.predict(obs)
        obs, _, dones, infos = env.step(a)
        steps += env.num_envs
        for i in np.flatnonzero(dones):
            results.append((infos[i]["course"], infos[i]["event"], infos[i]["steps"]))
    return results, steps / (time.time() - t0)


def check_rule(args) -> None:
    env = ParkourVecEnv(args.course.split(","), n_envs=args.n_envs, seed=0, build=not args.no_build)
    results, sps = run_episodes(env, RuleBasedAgent(), args.episodes)
    env.close()
    for course in sorted({r[0] for r in results}):
        rs = [r for r in results if r[0] == course]
        events = {e: sum(r[1] == e for r in rs) for e in ("goal", "fail", "timeout")}
        print(f"{course}: success {events['goal'] / len(rs):.2f} over {len(rs)} episodes  {events}")
    print(f"{sps:.0f} env steps/s")


def check_bench(args) -> None:
    env = ParkourVecEnv(args.course.split(","), n_envs=args.n_envs, seed=0, build=not args.no_build)
    agent = RandomAgent(seed=0)
    obs = env.reset()
    for _ in range(5):  # warm-up
        obs, *_ = env.step(agent.predict(obs)[0])
    t0 = time.time()
    for _ in range(args.steps):
        obs, *_ = env.step(agent.predict(obs)[0])
    dt = time.time() - t0
    env.close()
    sps = args.steps * args.n_envs / dt
    print(f"{args.n_envs} bots: {args.steps / dt:.1f} batched steps/s = {sps:.0f} env steps/s "
          f"(~{sps * 3600 / 1e6:.2f}M steps/hour)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("check", choices=["yaw", "rule", "bench"])
    p.add_argument("--course", default="train_1", help="course name, or several joined by commas")
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--no-build", action="store_true")
    args = p.parse_args()
    {"yaw": check_yaw, "rule": check_rule, "bench": check_bench}[args.check](args)


if __name__ == "__main__":
    main()
