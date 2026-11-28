"""Run one scripted episode and save a strip of front-camera frames plus stats."""

import sys

import numpy as np
from inspect_robots.scene import Scene
from PIL import Image

from inspect_robots_mujoco import MujocoPushEmbodiment, ScriptedPushPolicy

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 3
out = sys.argv[2] if len(sys.argv) > 2 else "episode.png"
env = MujocoPushEmbodiment(camera_size=256)
pol = ScriptedPushPolicy()
scene = Scene(id="demo", instruction="push the blue cube onto the green goal", init_seed=seed)
obs = env.reset(scene, seed=seed)
pol.reset(scene)
frames, start_cube, steps, done = [obs.images["front"]], obs.state["cube_pos"].copy(), 0, False
while not done and steps < 200:
    for a in pol.act(obs).actions:
        r = env.step(a)
        obs, steps = r.observation, steps + 1
        if steps % 12 == 0:
            frames.append(obs.images["front"])
        if r.terminated:
            done = True
            break
frames.append(obs.images["front"])
picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
Image.fromarray(np.concatenate(picks, axis=1)).save(out)
moved = float(np.linalg.norm(obs.state["cube_pos"][:2] - start_cube[:2]))
rotated = not np.allclose(env._data.qpos[6:10], [1, 0, 0, 0], atol=1e-3)
print(
    f"seed={seed} steps={steps} success={r.info['success']} cube_moved={moved:.3f}m "
    f"final_dist={r.info['distance']:.3f}m cube_rotated={rotated}"
)
env.close()
