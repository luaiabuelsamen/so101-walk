"""Unclamped SO-101 table-locomotion env (proprioception only, servo-realistic actuation).

Actuation model per joint (STS3215-class serial-bus position servo):
  * position actuator: tau = clip(kp*(q_cmd - q) - kv*qd, -tau_max, tau_max)
  * commanded target is rate-limited (servo goal speed ~4.8 rad/s)
  * 1-2 control steps of command latency (randomized per episode)
Domain randomization per episode: floor friction, link masses, kp/kv/torque limit, joint
damping/frictionloss, latency, and observation noise.
"""
import mujoco
import numpy as np

from .model import build_model

# Nominal pose: gripper tip resting on the table ~22 cm in front of the base, base flat.
Q0 = {
    "upright": np.array([0.0, 0.22, 0.16, 1.45, 0.0, 0.0]),
    # side: base lying on its +y side; arm folded so it lies along the table.
    "side": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
}
ACT_SCALE = np.array([0.8, 1.2, 1.2, 1.2, 1.0, 0.9])


class SO101WalkEnv:
    obs_dim = 26  # default; instances set self.obs_dim (32 with the action filter)
    act_dim = 6

    def __init__(self, seed=0, mode="upright", torque=1.5, randomize=True, ctrl_hz=40,
                 episode_s=10.0, latency=(1, 2), kp=200.0, kv=2.0, phase_hz=1.0,
                 w_rate=0.02, w_torque=0.002, w_limit=0.5, flip_penalty=20.0, w_fwd=100.0,
                 max_rate=0.12, timestep=0.005, flip_up=0.3, visual=False, w_alive=0.05,
                 w_yaw=0.0, w_lat=0.0, act_filter_hz=0.0):
        self.flip_up = flip_up  # terminate when base z-axis . world z < flip_up
        self.rng = np.random.default_rng(seed)
        # Optional first-order low-pass on the policy's joint targets (cutoff act_filter_hz). Stops
        # the policy from exploiting 20 Hz bang-bang chatter; the filter state is observed.
        self.act_filter_hz = act_filter_hz
        self.obs_dim = 26 + (6 if act_filter_hz > 0 else 0)
        self.mode = mode
        self.m = build_model(kp=kp, kv=kv, torque=torque, timestep=timestep, visual=visual)
        self.d = mujoco.MjData(self.m)
        self.randomize = randomize
        self.nsub = int(round(1.0 / ctrl_hz / timestep))
        self.ctrl_dt = self.nsub * timestep
        self.alpha = 1.0 - np.exp(-2 * np.pi * act_filter_hz * self.ctrl_dt) if act_filter_hz > 0 else 1.0
        self.T = int(round(episode_s / self.ctrl_dt))
        self.lat_range = latency
        self.phase_hz = phase_hz
        self.w = dict(yaw=w_yaw, lat=w_lat, alive=w_alive, rate=w_rate, torque=w_torque, limit=w_limit, flip=flip_penalty, fwd=w_fwd)
        self.max_rate = max_rate
        self.q0 = Q0[mode].copy()
        self.jlo = self.m.jnt_range[1:, 0].copy()
        self.jhi = self.m.jnt_range[1:, 1].copy()
        self.floor = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.base_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        # nominal parameters for randomization
        self.nom = dict(mass=self.m.body_mass.copy(), inertia=self.m.body_inertia.copy(),
                        gain=self.m.actuator_gainprm.copy(), bias=self.m.actuator_biasprm.copy(),
                        frange=self.m.actuator_forcerange.copy(), damp=self.m.dof_damping.copy(),
                        floss=self.m.dof_frictionloss.copy(), fric=self.m.geom_friction.copy())
        self.params = {}

    # ---------------------------------------------------------------- randomization
    def _randomize(self):
        m, n, r = self.m, self.nom, self.rng
        u = (lambda lo, hi, size=None: r.uniform(lo, hi, size)) if self.randomize else \
            (lambda lo, hi, size=None: np.full(size, 0.5 * (lo + hi)) if size else 0.5 * (lo + hi))
        fr = u(0.4, 1.2) if self.randomize else 0.8
        m.geom_friction[self.floor, 0] = fr
        ms = u(0.8, 1.2, m.nbody)
        m.body_mass[:] = n["mass"] * ms
        m.body_inertia[:] = n["inertia"] * ms[:, None]
        kps = u(0.8, 1.2, m.nu)
        kvs = u(0.8, 1.2, m.nu)
        m.actuator_gainprm[:, 0] = n["gain"][:, 0] * kps
        m.actuator_biasprm[:, 1] = n["bias"][:, 1] * kps
        m.actuator_biasprm[:, 2] = n["bias"][:, 2] * kvs
        ts = u(0.8, 1.2, m.nu)
        m.actuator_forcerange[:] = n["frange"] * ts[:, None]
        m.dof_damping[:] = n["damp"] * u(0.8, 1.2, m.nv)
        m.dof_frictionloss[:] = n["floss"] * u(0.8, 1.2, m.nv)
        lat = int(r.integers(self.lat_range[0], self.lat_range[1] + 1)) if self.randomize else self.lat_range[0]
        self.lat = lat
        self.params = dict(friction=float(fr), torque_scale=ts.copy(), latency=lat,
                           mass_scale=ms.copy())

    # ---------------------------------------------------------------- helpers
    def _q(self):
        return self.d.qpos[7:13]

    def _qd(self):
        return self.d.qvel[6:12]

    def base_xy(self):
        return self.d.xpos[self.base_id][:2].copy()

    def _yaw(self):
        R = self.d.xmat[self.base_id].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])

    def base_up(self):
        return self.d.xmat[self.base_id].reshape(3, 3)[2, 2]

    def _obs(self):
        q = self._q() + self.rng.normal(0, 0.005, 6)  # ~0.3 deg encoder noise
        qd = self._qd() + self.rng.normal(0, 0.1, 6)
        ph = 2 * np.pi * self.phase_hz * self.t * self.ctrl_dt
        parts = [q - self.q0, (self.prev_q - self.q0), 0.1 * qd, self.prev_a, [np.sin(ph), np.cos(ph)]]
        if self.act_filter_hz > 0:
            parts.append(self.filt - self.q0)
        o = np.concatenate(parts)
        self.prev_q = q
        return o.astype(np.float32)

    # ---------------------------------------------------------------- API
    def reset(self):
        self._randomize()
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[3:7] = [1, 0, 0, 0]
        q = np.clip(self.q0 + self.rng.normal(0, 0.05, 6), self.jlo, self.jhi)
        d.qpos[7:13] = q
        d.qpos[2] = 0.01
        d.ctrl[:] = q
        # settle 0.3 s holding the nominal pose
        for _ in range(int(0.3 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        self.target = d.ctrl.copy()
        self.queue = [self.target.copy() for _ in range(self.lat + 1)]
        self.prev_a = np.zeros(6)
        self.filt = self.target.copy()
        self.t = 0
        self.prev_q = self._q().copy()
        self.x_start = self.base_xy()
        self.flipped = False
        return self._obs()

    def step(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64), -1, 1)
        des = np.clip(self.q0 + ACT_SCALE * a, self.jlo, self.jhi)
        if self.act_filter_hz > 0:
            self.filt = self.filt + self.alpha * (des - self.filt)
            des = self.filt
        self.target = self.target + np.clip(des - self.target, -self.max_rate, self.max_rate)
        self.queue.append(self.target.copy())
        cmd = self.queue.pop(0)  # issued `lat` steps ago
        self.d.ctrl[:] = cmd
        x0 = self.d.xpos[self.base_id][0]
        y0 = self.d.xpos[self.base_id][1]
        yaw0 = self._yaw()
        tau2 = 0.0
        for _ in range(self.nsub):
            mujoco.mj_step(self.m, self.d)
            tau2 += float(np.sum(self.d.actuator_force ** 2))
        tau2 /= self.nsub
        dx = self.d.xpos[self.base_id][0] - x0
        dy = self.d.xpos[self.base_id][1] - y0
        dyaw = (self._yaw() - yaw0 + np.pi) % (2 * np.pi) - np.pi
        q = self._q()
        span = self.jhi - self.jlo
        near = np.clip((np.abs(q - 0.5 * (self.jhi + self.jlo)) - 0.45 * span) / (0.05 * span), 0, 1)
        r_fwd = self.w["fwd"] * dx
        r_rate = -self.w["rate"] * float(np.sum((a - self.prev_a) ** 2))
        r_tau = -self.w["torque"] * tau2
        r_lim = -self.w["limit"] * float(np.sum(near))
        # privileged shaping only (not observed): keep the gait straight and on-axis
        r_yaw = -self.w["yaw"] * (dyaw / self.ctrl_dt) ** 2
        r_lat = -self.w["lat"] * abs(dy)
        rew = r_fwd + r_rate + r_tau + r_lim + r_yaw + r_lat + self.w["alive"]
        self.prev_a = a
        self.t += 1
        term = False
        if self.base_up() < self.flip_up or not np.all(np.isfinite(self.d.qpos)):
            term = True
            self.flipped = True
            rew -= self.w["flip"]
        trunc = self.t >= self.T
        info = dict(r_yaw=r_yaw, r_lat=r_lat, r_fwd=r_fwd, r_rate=r_rate, r_tau=r_tau, r_lim=r_lim)
        return self._obs(), float(rew), term, trunc, info

    def distance(self):
        return float(self.base_xy()[0] - self.x_start[0])
