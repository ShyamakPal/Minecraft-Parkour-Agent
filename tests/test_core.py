"""Fast checks for the shared pieces. Run from the repo root: pytest -q"""

import numpy as np

from agents.baselines import RuleBasedAgent
from agents.evaluation import evaluate_course
from parkour_env.courses import TEST_COURSES, TRAIN_COURSES, load_course
from parkour_env.mock_env import MockParkourEnv
from parkour_env.obs import build_obs, grid_view, to_agent_frame
from parkour_env.reward import PathReward, advance_checkpoint, path_distance
from parkour_env.spec import (
    CELL_GOAL, CELL_HAZARD, CELL_SOLID, LAT_CENTER, OBS_DIM, OBS_SLICES, V_UNDER_FEET, Action,
)

ALL = TRAIN_COURSES + TEST_COURSES


def test_obs_dim_matches_spec():
    assert OBS_DIM == 145


def test_courses_load():
    for name in ALL:
        c = load_course(name)
        assert c.cell(*c.goal) == CELL_GOAL
        assert c.start[1] > c.fail_y


def test_agent_frame_convention():
    # yaw 0 faces +z: a point straight ahead is (right=0, up=0, fwd=+)
    assert np.allclose(to_agent_frame(np.array([0, 0, 5.0]), 0), [0, 0, 5])
    # facing +z, the agent's right is -x
    assert np.allclose(to_agent_frame(np.array([-3.0, 0, 0]), 0), [3, 0, 0])
    # yaw 90 faces -x
    assert np.allclose(to_agent_frame(np.array([-2.0, 0, 0]), 90), [0, 0, 2], atol=1e-9)


def test_grid_sees_floor_and_gap():
    c = load_course("train_1")  # platform z 0..3, 1-block gap at z=4
    pos = np.array([0.5, 1.0, 2.5])
    o = build_obs(pos, np.zeros(3), 0.0, True, False, pos, pos, None, c.cell_at)
    g = grid_view(o)[LAT_CENTER]
    assert g[V_UNDER_FEET, 0] == CELL_SOLID  # standing on z=2
    assert g[V_UNDER_FEET, 1] == CELL_SOLID  # z=3
    assert g[V_UNDER_FEET, 2] == 0.0          # z=4 gap
    assert g[V_UNDER_FEET, 3] == CELL_SOLID  # z=5 landing


def test_lava_is_hazard_in_grid():
    c = load_course("train_3")  # lava at z=5..6, y=0
    pos = np.array([0.5, 1.0, 3.5])
    o = build_obs(pos, np.zeros(3), 0.0, True, False, pos, pos, None, c.cell_at)
    assert grid_view(o)[LAT_CENTER][V_UNDER_FEET, 2] == CELL_HAZARD


def test_path_reward_progress_is_positive():
    targets = load_course("train_3").path_targets()
    r = PathReward(targets)
    r.reset(np.array([0.5, 1.0, 1.5]))
    assert r.step(np.array([0.5, 1.0, 2.5]), "none") > 0  # moved toward checkpoint
    assert r.step(np.array([0.5, 1.0, 1.5]), "none") < 0  # moved back


def test_checkpoint_advances_and_path_shrinks():
    targets = load_course("train_3").path_targets()
    at_cp = targets[0].copy()
    assert advance_checkpoint(at_cp, targets, 0) == 1
    assert path_distance(at_cp, targets, 1) < path_distance(np.array([0.5, 1, 1.5]), targets, 0)


def test_mock_env_timeout_and_fail():
    env = MockParkourEnv(["train_1"], max_steps=10)
    env.reset(seed=0)
    for _ in range(10):
        _, _, term, trunc, info = env.step(Action.NOOP)
    assert trunc and not term and info["event"] == "timeout"

    env = MockParkourEnv(["train_1"])
    env.reset(seed=0)
    for _ in range(50):
        _, _, term, _, info = env.step(Action.FORWARD)
        if term:
            break
    assert info["event"] == "fail"


def test_prev_action_one_hot():
    env = MockParkourEnv(["train_1"])
    env.reset(seed=0)
    o, *_ = env.step(Action.SPRINT)
    pa = o[OBS_SLICES["prev_action"]]
    assert pa.sum() == 1 and pa[Action.SPRINT] == 1


def test_rule_based_clears_training_courses():
    # sanity check that the training courses are possible in the mock physics
    for c in TRAIN_COURSES:
        assert evaluate_course(RuleBasedAgent(), c, episodes=20)["success_rate"] >= 0.8, c
