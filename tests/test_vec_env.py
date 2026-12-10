"""ParkourVecEnv against fake RCON + bot server (no Minecraft needed)."""

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

from agents.baselines import RuleBasedAgent
from parkour_env.atlas import CourseAtlas, fill_commands
from parkour_env.courses import TEST_COURSES, TRAIN_COURSES, load_course
from parkour_env.mc_config import MCConfig
from parkour_env.spec import CELL_GOAL, CELL_SOLID, OBS_DIM, Action
from parkour_env.vec_env import ParkourVecEnv
from tests.fake_mc import FakeBotClient, FakeRcon

ALL = TRAIN_COURSES + TEST_COURSES


def make(courses, n_envs=4, **kw):
    rcon = FakeRcon()
    client = FakeBotClient(rcon)
    env = ParkourVecEnv(courses, n_envs=n_envs, seed=0, config=MCConfig(rcon_password="x"),
                        client=client, rcon=rcon, verbose=False, **kw)
    return env, rcon, client


def test_atlas_builds_every_course_where_the_env_expects_it():
    env, rcon, _ = make(ALL, n_envs=2)
    for s in env.atlas.slots:
        c = env.courses[s.course]
        lo, hi = c.bounds()
        for x in range(lo[0] - 1, hi[0] + 2):
            for y in range(lo[1] - 1, hi[1] + 2):
                for z in range(lo[2] - 1, hi[2] + 2):
                    want = c.cell(x, y, z)
                    want = CELL_SOLID if want == CELL_GOAL else want
                    got = rcon.cell_at(*(s.origin + (x, y, z)))
                    assert got == want, (s.course, s.copy, (x, y, z))
    # copies don't overlap
    boxes = [s.box for s in env.atlas.slots]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[3] < b[0] or b[3] < a[0] or a[5] < b[2] or b[5] < a[2]


def test_fill_commands_respect_limit():
    for cmd in fill_commands(0, 0, 0, 99, 20, 99, "minecraft:air"):
        x0, y0, z0, x1, y1, z1 = map(int, cmd.split()[1:7])
        assert (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) <= 32768


def test_reset_gives_local_obs_like_mock():
    env, _, _ = make(["train_1"], n_envs=3)
    obs = env.reset()
    assert obs.shape == (3, OBS_DIM)
    c = load_course("train_1")
    for i in range(3):
        assert np.abs(env._pos[i] - c.start).max() <= 0.2 + 1e-9  # local coords, not world
        assert env._on_ground[i]


def test_rule_based_clears_courses_through_the_vec_env():
    for course in TRAIN_COURSES + TEST_COURSES:
        env, _, _ = make([course], n_envs=4)
        venv = VecMonitor(env, info_keywords=("is_success", "course"))
        obs = venv.reset()
        results = []
        agent = RuleBasedAgent()
        while len(results) < 12:
            a, _ = agent.predict(obs)
            obs, r, dones, infos = venv.step(a)
            for i in np.flatnonzero(dones):
                info = infos[i]
                assert "terminal_observation" in info and "episode" in info
                assert info["TimeLimit.truncated"] == (info["event"] == "timeout")
                results.append(info["is_success"])
        rate = np.mean(results)
        if course in TRAIN_COURSES:
            assert rate >= 0.8, (course, rate)
        print(course, rate)


def test_dead_bot_ends_episode_as_fail_and_resets():
    env, _, client = make(["train_1"], n_envs=2)
    env.reset()
    client.kill_next_step.add(1)
    _, _, dones, infos = env.step(np.array([Action.NOOP, Action.NOOP]))
    assert dones.tolist() == [False, True]
    assert infos[1]["event"] == "fail" and infos[1]["is_success"] is False
    assert env._steps[1] == 0


def test_timeout_is_truncation():
    env, _, _ = make(["train_1"], n_envs=1, max_steps=5)
    env.reset()
    for _ in range(5):
        _, _, dones, infos = env.step(np.array([Action.NOOP]))
    assert dones[0] and infos[0]["event"] == "timeout" and infos[0]["TimeLimit.truncated"]


def test_sb3_ppo_runs_on_it():
    env, _, _ = make(["train_1", "train_2"], n_envs=4)
    model = PPO("MlpPolicy", VecMonitor(env), n_steps=32, batch_size=64, n_epochs=1, device="cpu", seed=0)
    model.learn(256)


def test_atlas_shares_copies_when_full():
    c = {"train_1": load_course("train_1")}
    atlas = CourseAtlas(c, copies=1)
    rng = np.random.default_rng(0)
    a = atlas.acquire("train_1", rng)
    b = atlas.acquire("train_1", rng)
    assert a == b == 0
