"""MuJoCo cube-push embodiment: real contact physics, no GPU, no robot.

A spherical pusher on three position-controlled slide joints must shove a free
cube across a table until the cube's centre sits inside a goal disc. The action
is a world-frame end-effector displacement (``dx, dy, dz`` in metres per step).
Unlike a kinematic toy world, the cube slides, spins and drifts under contact
and friction, so a policy has to re-approach when a push goes off line.

Rendering uses MuJoCo's offscreen renderer. On a Linux machine with no display
this module defaults ``MUJOCO_GL`` to ``egl``; set it yourself (``osmesa``,
``glfw``) to override, or pass ``camera_size=0`` to run without cameras.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np
from inspect_robots.scene import Scene
from inspect_robots.spaces import (
    ActionSemantics,
    Box,
    CameraSpec,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.types import Action, Observation, StepResult

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):  # pragma: no branch
    os.environ.setdefault("MUJOCO_GL", "egl")

CAMERAS = ("front", "top")
WORKSPACE = 0.25  # pusher and objects stay within +/- this many metres in x and y
PUSHER_RADIUS = 0.02
CUBE_HALF = 0.025
Z_MIN, Z_MAX = PUSHER_RADIUS, 0.20

_XML = f"""
<mujoco model="inspect_robots_push">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><global offwidth="512" offheight="512"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".82 .82 .80" rgb2=".74 .74 .72"
             width="256" height="256"/>
    <material name="table" texture="grid" texrepeat="8 8"/>
    <texture type="skybox" builtin="gradient" rgb1=".55 .65 .78" rgb2=".95 .96 .98"
             width="64" height="64"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse=".9 .9 .9"/>
    <geom name="table" type="plane" size=".4 .4 .01" material="table" friction="0.6 0.005 0.0001"/>
    <site name="goal" type="cylinder" pos="0 0 0.0005" size="0.03 0.0005" rgba="0.1 0.7 0.2 0.6"/>
    <camera name="front" pos="0 -0.58 0.62" xyaxes="1 0 0 0 0.74 0.67"/>
    <camera name="top" pos="0 0 0.75" xyaxes="1 0 0 0 1 0"/>
    <body name="pusher" pos="0 0 0" gravcomp="1">
      <joint name="px" type="slide" axis="1 0 0" range="-{WORKSPACE} {WORKSPACE}" damping="20"/>
      <joint name="py" type="slide" axis="0 1 0" range="-{WORKSPACE} {WORKSPACE}" damping="20"/>
      <joint name="pz" type="slide" axis="0 0 1" range="{Z_MIN} {Z_MAX}" damping="20"/>
      <geom name="pusher" type="sphere" size="{PUSHER_RADIUS}" mass="0.5" rgba="0.85 0.15 0.15 1"/>
    </body>
    <body name="cube" pos="0.1 0 {CUBE_HALF}">
      <freejoint name="cube"/>
      <geom name="cube" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="0.1"
            rgba="0.15 0.35 0.85 1" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="px" kp="400" ctrlrange="-{WORKSPACE} {WORKSPACE}"/>
    <position joint="py" kp="400" ctrlrange="-{WORKSPACE} {WORKSPACE}"/>
    <position joint="pz" kp="400" ctrlrange="{Z_MIN} {Z_MAX}"/>
  </actuator>
</mujoco>
"""


class MujocoPushEmbodiment:
    """Push a cube onto a goal disc with a position-controlled spherical pusher."""

    def __init__(
        self,
        *,
        max_step: float = 0.02,
        goal_radius: float = 0.03,
        control_hz: float = 10.0,
        camera_size: int = 128,
    ):
        from inspect_robots.embodiment import (
            AUTO_RESET,
            PRIVILEGED_SUCCESS,
            RENDERABLE,
            RESETTABLE,
            SEEDABLE,
            EmbodimentInfo,
        )

        if max_step <= 0 or goal_radius <= 0 or control_hz <= 0 or camera_size < 0:
            raise ValueError(
                "max_step, goal_radius and control_hz must be positive; camera_size >= 0"
            )
        self.max_step = float(max_step)
        self.goal_radius = float(goal_radius)
        self.camera_size = int(camera_size)
        self.num_steps = 0
        self._model: Any = None
        self._data: Any = None
        self._renderer: Any = None
        self._target = np.zeros(3)
        self._goal = np.zeros(2)
        self._control_hz = float(control_hz)

        cameras = (
            tuple(
                CameraSpec(name=c, height=self.camera_size, width=self.camera_size) for c in CAMERAS
            )
            if self.camera_size
            else ()
        )
        state = StateSpec(
            fields=(
                StateField(key="eef_pos", shape=(3,), unit="m"),
                StateField(key="cube_pos", shape=(3,), unit="m"),
                StateField(key="goal_pos", shape=(2,), unit="m"),
            )
        )
        s = self.max_step
        caps = {SEEDABLE, RESETTABLE, AUTO_RESET, PRIVILEGED_SUCCESS}
        if cameras:
            caps.add(RENDERABLE)
        self.info = EmbodimentInfo(
            name="mujoco_push",
            action_space=Box(
                shape=(3,),
                low=np.array([-s, -s, -s]),
                high=np.array([s, s, s]),
                semantics=ActionSemantics(
                    control_mode="eef_delta_pos", frame="world", dim_labels=("dx", "dy", "dz")
                ),
            ),
            observation_space=ObservationSpace(cameras=cameras, state_keys=state.keys, state=state),
            control_hz=self._control_hz,
            is_simulated=True,
            capabilities=frozenset(caps),
            morphology="mujoco-point-pusher",
            environment_id="mujoco",
            docs=(
                "A red sphere (radius 0.02 m) pushes a blue 0.05 m cube on a table. "
                "Actions move the sphere's target by (dx, dy, dz) metres in the world "
                "frame: +x right and +y away from the front camera, +z up. The sphere "
                f"stays within +/-{WORKSPACE} m in x and y and {Z_MIN}-{Z_MAX} m in z. "
                "Success: the cube's centre within the green goal disc "
                f"(radius {self.goal_radius} m). Lift above 0.06 m to pass over the cube."
            ),
        )

    # -- lifecycle -----------------------------------------------------------

    def _ensure_model(self) -> None:
        if self._model is None:
            import mujoco

            self._model = mujoco.MjModel.from_xml_string(_XML)
            self._data = mujoco.MjData(self._model)
            self._substeps = max(1, round(1.0 / (self._control_hz * self._model.opt.timestep)))
            if self.camera_size:
                self._renderer = mujoco.Renderer(self._model, self.camera_size, self.camera_size)

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """Seed a cube and goal at least 0.10 m apart and park the pusher in a corner."""
        import mujoco

        self._ensure_model()
        rng = np.random.default_rng(seed if seed is not None else 0)
        lim = WORKSPACE - 0.07
        while True:
            cube = rng.uniform(-lim, lim, size=2)
            goal = rng.uniform(-lim, lim, size=2)
            if np.linalg.norm(goal - cube) >= 0.10:
                break
        m, d = self._model, self._data
        mujoco.mj_resetData(m, d)
        start = np.array([-WORKSPACE + 0.03, -WORKSPACE + 0.03, 0.10])
        d.qpos[0:3] = start
        d.qpos[3:6] = (cube[0], cube[1], CUBE_HALF)
        d.qpos[6:10] = (1.0, 0.0, 0.0, 0.0)
        d.ctrl[:] = start
        self._target = start.copy()
        self._goal = goal
        m.site_pos[m.site("goal").id][:2] = goal
        mujoco.mj_forward(m, d)
        self.num_steps = 0
        return self._observe(scene.instruction)

    def step(self, action: Action) -> StepResult:
        """Move the pusher target by a clamped delta and simulate one control period."""
        import mujoco

        if self._model is None:
            raise RuntimeError("call reset() before step()")
        self.num_steps += 1
        delta = np.clip(np.asarray(action.data, dtype=np.float64), -self.max_step, self.max_step)
        # Hard safety clamp on the summed command, independent of any guard.
        lo = np.array([-WORKSPACE, -WORKSPACE, Z_MIN])
        hi = np.array([WORKSPACE, WORKSPACE, Z_MAX])
        self._target = np.clip(self._target + delta, lo, hi)
        self._data.ctrl[:] = self._target
        for _ in range(self._substeps):
            mujoco.mj_step(self._model, self._data)
        cube = self._cube_pos()
        dist = float(np.linalg.norm(cube[:2] - self._goal))
        off_table = bool(np.any(np.abs(cube[:2]) > 0.39) or cube[2] < -0.05)
        success = dist <= self.goal_radius and not off_table
        reason = "success" if success else ("out_of_bounds" if off_table else None)
        return StepResult(
            observation=self._observe(None),
            reward=-dist,
            terminated=success or off_table,
            termination_reason=reason,
            truncated=False,
            info={"success": success, "distance": dist},
        )

    def close(self) -> None:
        """Release the offscreen renderer and the model."""
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = None
        self._model = None
        self._data = None

    # -- observation ---------------------------------------------------------

    def _cube_pos(self) -> np.ndarray:
        return np.array(self._data.qpos[3:6], dtype=np.float64)

    def _observe(self, instruction: str | None) -> Observation:
        images: dict[str, np.ndarray] = {}
        if self._renderer is not None:
            for cam in CAMERAS:
                self._renderer.update_scene(self._data, camera=cam)
                images[cam] = np.asarray(self._renderer.render(), dtype=np.uint8).copy()
        return Observation(
            images=images,
            state={
                "eef_pos": np.array(self._data.qpos[0:3], dtype=np.float64),
                "cube_pos": self._cube_pos(),
                "goal_pos": self._goal.astype(np.float64).copy(),
            },
            instruction=instruction,
        )
