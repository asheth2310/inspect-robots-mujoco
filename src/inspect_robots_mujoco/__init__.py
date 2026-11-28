"""MuJoCo embodiments, a baseline policy and a task for Inspect Robots.

Installing this package registers, through entry points:

- embodiment ``mujoco_push``: push a cube onto a goal disc with real contact physics;
- policy ``mujoco_push_scripted``: a closed-loop scripted pushing baseline;
- task ``mujoco-push``: seeded cube and goal layouts scored by ``success_at_end``.
"""

from __future__ import annotations

from inspect_robots.scene import Scene
from inspect_robots.scorer import success_at_end
from inspect_robots.task import Task

from inspect_robots_mujoco.policy import ScriptedPushPolicy
from inspect_robots_mujoco.push import MujocoPushEmbodiment

__all__ = ["INSTRUCTION", "MujocoPushEmbodiment", "ScriptedPushPolicy", "mujoco_push_task"]

INSTRUCTION = "push the blue cube onto the green goal"


def mujoco_push_task(num_scenes: int = 10, max_steps: int = 200) -> Task:
    """Seeded cube/goal layouts; success is the cube inside the goal disc."""
    return Task(
        name="mujoco-push",
        scenes=[
            Scene(
                id=f"layout-{i}", instruction="push the blue cube onto the green goal", init_seed=i
            )
            for i in range(num_scenes)
        ],
        scorer=success_at_end(),
        max_steps=max_steps,
    )
