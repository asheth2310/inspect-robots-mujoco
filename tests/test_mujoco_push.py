import os

import numpy as np
import pytest
from inspect_robots import eval as run_eval
from inspect_robots.conformance import (
    assert_embodiment_conformant,
    check_evaluation_interface,
)
from inspect_robots.registry import registered, resolve
from inspect_robots.scene import Scene
from inspect_robots.types import Action

from inspect_robots_mujoco import MujocoPushEmbodiment, ScriptedPushPolicy, mujoco_push_task

# GitHub macOS runners have no OpenGL context; CI sets this there to test physics only.
RENDER = os.environ.get("MUJOCO_NO_RENDER") != "1"
CAMERA = 32 if RENDER else 0

SCENE = Scene(id="s", instruction="push the blue cube onto the green goal", init_seed=0)


@pytest.fixture
def env():
    e = MujocoPushEmbodiment(camera_size=CAMERA)
    yield e
    e.close()


def test_conformant_and_evaluation_interface():
    assert_embodiment_conformant(MujocoPushEmbodiment().info)
    assert check_evaluation_interface(MujocoPushEmbodiment()).ok


def test_registered_through_entry_points():
    assert "mujoco_push" in registered("embodiment")
    assert "mujoco_push_scripted" in registered("policy")
    assert "mujoco-push" in registered("task")
    assert isinstance(resolve("embodiment", "mujoco_push", camera_size=0), MujocoPushEmbodiment)


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        MujocoPushEmbodiment(max_step=0)
    with pytest.raises(ValueError):
        MujocoPushEmbodiment(camera_size=-1)


def test_step_before_reset_is_an_error():
    with pytest.raises(RuntimeError):
        MujocoPushEmbodiment(camera_size=0).step(Action(data=np.zeros(3)))


def test_reset_is_seeded_and_observation_matches_spaces(env):
    a = env.reset(SCENE, seed=5)
    b = env.reset(SCENE, seed=5)
    c = env.reset(SCENE, seed=6)
    np.testing.assert_array_equal(a.state["cube_pos"], b.state["cube_pos"])
    assert not np.array_equal(a.state["cube_pos"], c.state["cube_pos"])
    if RENDER:
        assert set(a.images) == {"front", "top"}
        assert a.images["front"].shape == (32, 32, 3) and a.images["front"].dtype == np.uint8
    assert np.linalg.norm(a.state["goal_pos"] - a.state["cube_pos"][:2]) >= 0.10
    assert a.instruction == SCENE.instruction
    assert env.reset(SCENE).state["goal_pos"].shape == (2,)  # seed=None uses seed 0


def test_no_cameras_mode():
    e = MujocoPushEmbodiment(camera_size=0)
    assert e.info.observation_space.cameras == ()
    assert e.reset(SCENE, seed=0).images == {}
    e.close()


def test_actions_are_clamped_and_move_the_pusher(env):
    obs = env.reset(SCENE, seed=1)
    start = obs.state["eef_pos"].copy()
    r = env.step(Action(data=np.array([5.0, 0.0, 0.0])))  # far beyond max_step
    moved = r.observation.state["eef_pos"] - start
    assert 0.005 < moved[0] <= env.max_step + 1e-3
    assert abs(moved[1]) < 1e-3
    assert r.reward == pytest.approx(-r.info["distance"])
    assert not r.terminated and r.termination_reason is None


def test_scripted_policy_pushes_cube_to_goal(env):
    pol = ScriptedPushPolicy()
    for seed in range(3):
        scene = Scene(id=f"s{seed}", instruction="push", init_seed=seed)
        obs = env.reset(scene, seed=seed)
        pol.reset(scene)
        start_cube = obs.state["cube_pos"].copy()
        result = None
        for _ in range(100):
            for action in pol.act(obs).actions:
                result = env.step(action)
                obs = result.observation
                if result.terminated:
                    break
            if result is not None and result.terminated:
                break
        assert result is not None and result.info["success"], f"seed {seed}"
        assert result.termination_reason == "success"
        # Contact physics actually moved the cube.
        assert np.linalg.norm(obs.state["cube_pos"][:2] - start_cube[:2]) > 0.05
    assert pol.num_inferences > 0


def test_pushing_the_cube_off_the_table_ends_the_trial(env):
    env.reset(SCENE, seed=0)
    env._data.qpos[3:6] = (0.5, 0.0, 0.025)  # the cube was shoved off the edge
    r = env.step(Action(data=np.zeros(3)))
    assert r.terminated and r.termination_reason == "out_of_bounds"
    assert not r.info["success"]


def test_waypoint_branches():
    pol = ScriptedPushPolicy()
    cube = np.array([0.0, 0.0, 0.025])
    goal = np.array([0.2, 0.0])
    # In the corridor behind the cube: push toward the goal at table height.
    w = pol.waypoint(np.array([-0.06, 0.0, 0.023]), cube, goal)
    assert w[0] > 0 and w[2] < 0.03
    # Low beside the cube, off line: lift.
    w = pol.waypoint(np.array([0.0, 0.05, 0.023]), cube, goal)
    assert w[2] > 0.05
    # High and away: fly to the standoff point at travel height.
    w = pol.waypoint(np.array([0.2, 0.2, 0.08]), cube, goal)
    assert w[2] > 0.05 and w[0] < 0
    # Low and far: travel low.
    w = pol.waypoint(np.array([-0.2, 0.2, 0.023]), cube, goal)
    assert w[2] < 0.03
    # Above the standoff point: descend.
    behind = pol.waypoint(np.array([0.2, 0.2, 0.08]), cube, goal)
    w = pol.waypoint(np.array([behind[0], behind[1], 0.08]), cube, goal)
    assert w[2] < 0.03
    # Cube already on the goal: a default direction, no division by zero.
    assert np.all(np.isfinite(pol.waypoint(np.array([0.1, 0.1, 0.08]), cube, cube[:2])))


def test_task_definition():
    task = mujoco_push_task(num_scenes=3, max_steps=50)
    assert task.name == "mujoco-push"
    assert len(list(task.scenes)) == 3


def test_full_eval_through_the_framework():
    (log,) = run_eval(
        mujoco_push_task(num_scenes=2, max_steps=200),
        ScriptedPushPolicy(),
        MujocoPushEmbodiment(camera_size=0),
    )
    assert log.status == "success"
    assert log.results.metrics["success_at_end"] == 1.0
