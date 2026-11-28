# inspect-robots-mujoco

[![CI](https://github.com/asheth2310/inspect-robots-mujoco/actions/workflows/ci.yml/badge.svg)](https://github.com/asheth2310/inspect-robots-mujoco/actions/workflows/ci.yml)

MuJoCo embodiments for [Inspect Robots](https://github.com/robocurve/inspect-robots): evaluate
policies against real contact physics on any laptop, with no GPU and no robot.

![A red pusher shoves the blue cube onto the green goal](assets/mujoco_push_demo.gif)

Inspect Robots ships a dependency-free 2D mock world (`cubepick`) and an Isaac Lab adapter that
needs an NVIDIA GPU. This plugin sits between them: a small 3D task where the object slides,
spins and drifts under friction, so a policy has to react to what the physics does. MuJoCo
installs from PyPI wheels and renders offscreen.

## Install

```bash
uv pip install inspect-robots inspect-robots-mujoco
inspect-robots list            # shows mujoco_push, mujoco_push_scripted, mujoco-push
```

## Run

```bash
inspect-robots run --task mujoco-push --policy mujoco_push_scripted --embodiment mujoco_push
inspect-robots view logs/      # HTML viewer; add --store-frames to the run to keep camera frames
```

More layouts, a tighter time budget, or no cameras for fast runs:

```bash
inspect-robots run --task mujoco-push -T num_scenes=50 -T max_steps=150 \
    --policy mujoco_push_scripted --embodiment mujoco_push -E camera_size=0
```

## What's included

| Component | Name | What it does |
| --- | --- | --- |
| Embodiment | `mujoco_push` | A 0.02 m spherical pusher on three position-controlled slide joints and a free 0.05 m cube on a table. Action: `eef_delta_pos` (dx, dy, dz) in metres, at most 0.02 m per step at 10 Hz. State: `eef_pos`, `cube_pos`, `goal_pos`. Cameras: `front` and `top`, 128 px by default. Ends with `success` when the cube's centre is inside the 0.03 m goal disc, or `out_of_bounds` if the cube leaves the table. |
| Policy | `mujoco_push_scripted` | A closed-loop scripted baseline that reads privileged state: line up behind the cube, push, and lift and re-approach when the cube drifts off line. |
| Task | `mujoco-push` | Seeded layouts (`num_scenes`, default 10) with the cube and goal at least 0.10 m apart, scored by `success_at_end`. |

Embodiment options (`-E key=value`): `max_step` (m, default 0.02), `goal_radius` (m, 0.03),
`control_hz` (10), `camera_size` (pixels, 128; 0 turns cameras off).

## Baseline

`python scripts/baseline.py 200` on seeds 0–199:

| Policy | Layouts | Success | Steps (mean / median / max) |
| --- | --- | --- | --- |
| `mujoco_push_scripted` | 200 | 200/200 | 38.2 / 38 / 66 |

The scripted policy reads exact positions, so this is a sanity check that every layout is
solvable, not a target. The interesting comparison is policies that work from the cameras.

The embodiment publishes operating notes through `EmbodimentInfo.docs` (frames, workspace limits,
how high to lift to clear the cube), which `inspect-robots-agent` injects into an LLM's prompt.
LLM agent results are not reported here yet.

## Headless rendering

On Linux with no display the plugin defaults `MUJOCO_GL` to `egl`. Set `MUJOCO_GL=osmesa` on
CPU-only machines without EGL, or pass `-E camera_size=0` to skip rendering.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest                  # 100% coverage gate, same as inspect-robots core
```

CI runs everything on Linux (Python 3.11 and 3.12, offscreen rendering via OSMesa) and the
physics, policy, baseline and CLI checks on macOS. GitHub's macOS runners have no OpenGL context,
so camera rendering on macOS is not exercised in CI.

The suite checks the embodiment with `assert_embodiment_conformant` and
`check_evaluation_interface` from `inspect_robots.conformance`, and runs a full `eval()` end to
end.

## License

MIT
