"""A scripted pushing baseline for ``mujoco_push``.

Closed-loop and stateless: every inference re-reads the pusher, cube and goal
positions, so when contact sends the cube off line the policy lifts, flies back
behind the cube and pushes again. It is a reference point for learned and LLM
policies, not an upper bound.
"""

from __future__ import annotations

import numpy as np
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.scene import Scene
from inspect_robots.spaces import ActionSemantics, Box, ObservationSpace
from inspect_robots.types import Action, ActionChunk, Observation

from inspect_robots_mujoco.push import CUBE_HALF, PUSHER_RADIUS

_LOW_Z = PUSHER_RADIUS + 0.003  # pushing height: the sphere's centre just above the table
_HIGH_Z = 0.08  # travel height: clears the cube
_STANDOFF = CUBE_HALF + PUSHER_RADIUS + 0.015  # where to stand behind the cube


class ScriptedPushPolicy:
    """Approach from behind the cube on the goal line, then push it to the goal."""

    def __init__(self, *, chunk_size: int = 2, max_step: float = 0.02, lateral_tol: float = 0.012):
        self.chunk_size = int(chunk_size)
        self.max_step = float(max_step)
        self.lateral_tol = float(lateral_tol)
        self.num_inferences = 0
        self.info = PolicyInfo(
            name="mujoco_push_scripted",
            action_space=Box(
                shape=(3,),
                semantics=ActionSemantics(control_mode="eef_delta_pos", frame="world"),
            ),
            observation_space=ObservationSpace(
                state_keys=frozenset({"eef_pos", "cube_pos", "goal_pos"})
            ),
        )
        self.config = PolicyConfig(action_horizon=self.chunk_size)

    def reset(self, scene: Scene) -> None:
        """Clear the inference counter; the policy keeps no other state."""
        self.num_inferences = 0

    def waypoint(self, eef: np.ndarray, cube: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """The point to move toward next, given where everything is now."""
        to_goal = goal - cube[:2]
        dist = float(np.linalg.norm(to_goal))
        direction = to_goal / dist if dist > 1e-9 else np.array([1.0, 0.0])
        rel = eef[:2] - cube[:2]
        along = float(rel @ direction)
        lateral = float(np.linalg.norm(rel - along * direction))
        behind = cube[:2] - direction * _STANDOFF
        low = eef[2] < 0.04

        if low and along < 0 and lateral < self.lateral_tol:
            # In the pushing corridor: drive through the cube toward the goal.
            push_to = cube[:2] + direction * min(dist, 0.03)
            return np.array([push_to[0], push_to[1], _LOW_Z])
        if low and float(np.linalg.norm(rel)) < _STANDOFF + 0.02:
            # Low and beside the cube but off line: lift straight up first.
            return np.array([eef[0], eef[1], _HIGH_Z])
        if float(np.linalg.norm(eef[:2] - behind)) > 0.006:
            # Fly to the standoff point at a height that clears the cube.
            return np.array([behind[0], behind[1], _HIGH_Z if not low else _LOW_Z])
        # Above (or at) the standoff point: descend.
        return np.array([behind[0], behind[1], _LOW_Z])

    def act(self, observation: Observation) -> ActionChunk:
        """Plan a short chunk of bounded steps toward the current waypoint."""
        self.num_inferences += 1
        eef = np.asarray(observation.state["eef_pos"], dtype=np.float64).copy()
        cube = np.asarray(observation.state["cube_pos"], dtype=np.float64)
        goal = np.asarray(observation.state["goal_pos"], dtype=np.float64)
        actions: list[Action] = []
        for _ in range(self.chunk_size):
            delta = self.waypoint(eef, cube, goal) - eef
            norm = float(np.max(np.abs(delta)))
            if norm > self.max_step:
                delta = delta / norm * self.max_step
            actions.append(Action(data=delta))
            eef = eef + delta
        return ActionChunk(actions=actions)
