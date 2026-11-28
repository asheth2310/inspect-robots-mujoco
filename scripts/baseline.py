"""Success rate and steps for the scripted baseline over seeded layouts."""

import sys

import numpy as np
from inspect_robots.scene import Scene

from inspect_robots_mujoco import INSTRUCTION, MujocoPushEmbodiment, ScriptedPushPolicy

n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
env, pol = MujocoPushEmbodiment(camera_size=0), ScriptedPushPolicy()
steps_ok, failures = [], []
for seed in range(n):
    scene = Scene(id=f"layout-{seed}", instruction=INSTRUCTION, init_seed=seed)
    obs, steps, result = env.reset(scene, seed=seed), 0, None
    pol.reset(scene)
    while steps < max_steps and not (result and result.terminated):
        for action in pol.act(obs).actions:
            result = env.step(action)
            obs, steps = result.observation, steps + 1
            if result.terminated or steps >= max_steps:
                break
    if result and result.info["success"]:
        steps_ok.append(steps)
    else:
        failures.append(seed)
print(
    f"success {len(steps_ok)}/{n}; steps mean {np.mean(steps_ok):.1f}, "
    f"median {np.median(steps_ok):.0f}, max {max(steps_ok)}; failed seeds {failures}"
)
sys.exit(0 if not failures else 1)
