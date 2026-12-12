"""Offscreen rendering (set MUJOCO_GL=egl or osmesa when headless) and trajectory saving."""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import imageio
import mujoco
import numpy as np


class Recorder:
    def __init__(self, env, width=480, height=360, fps=40):
        self.env = env
        self.r = mujoco.Renderer(env.m, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance = 0.75
        self.cam.elevation = -22
        self.cam.azimuth = 120
        self.opt = mujoco.MjvOption()
        self.frames, self.qpos, self.ctrl = [], [], []
        self.fps = fps

    def capture(self):
        d = self.env.d
        bx = d.xpos[self.env.base_id]
        self.cam.lookat[:] = [bx[0] + 0.12, bx[1], 0.06]
        self.r.update_scene(d, camera=self.cam, scene_option=self.opt)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # OSMesa shadow maps glitch
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.frames.append(self.r.render().copy())
        self.qpos.append(d.qpos.copy())
        self.ctrl.append(d.ctrl.copy())

    def close(self):
        # A second OSMesa Renderer opened while the first is alive renders a corrupted (flipped)
        # view; always close before opening another.
        self.r.close()

    def save(self, video_path, npz_path=None, **meta):
        if self.frames:
            imageio.mimsave(video_path, self.frames, fps=self.fps, macro_block_size=8)
        if npz_path:
            np.savez(npz_path, qpos=np.array(self.qpos), ctrl=np.array(self.ctrl),
                     dt=self.env.ctrl_dt, **{k: np.asarray(v) for k, v in meta.items()})
