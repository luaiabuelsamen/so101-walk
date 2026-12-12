"""Multiprocess vectorized wrapper: W worker processes, each stepping K envs serially."""
import multiprocessing as mp

import numpy as np

from .env import SO101WalkEnv


def _worker(conn, seeds, env_kw):
    envs = [SO101WalkEnv(seed=s, **env_kw) for s in seeds]
    K = len(envs)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(np.stack([e.reset() for e in envs]))
        elif cmd == "step":
            obs = np.zeros((K, envs[0].obs_dim), np.float32)
            fin = np.zeros_like(obs)
            rew = np.zeros(K, np.float32)
            term = np.zeros(K, bool)
            trunc = np.zeros(K, bool)
            eps = []
            for i, e in enumerate(envs):
                o, r, te, tr, info = e.step(data[i])
                rew[i], term[i], trunc[i] = r, te, tr
                fin[i] = o
                if te or tr:
                    eps.append(dict(dist=e.distance(), flipped=e.flipped, len=e.t,
                                    friction=e.params["friction"], latency=e.params["latency"]))
                    o = e.reset()
                obs[i] = o
            conn.send((obs, rew, term, trunc, fin, eps))
        elif cmd == "close":
            conn.close()
            return


class VecEnv:
    def __init__(self, n_workers, envs_per_worker, seed=0, **env_kw):
        ctx = mp.get_context("fork")
        self.conns, self.procs = [], []
        self.K = envs_per_worker
        self.n = n_workers * envs_per_worker
        for w in range(n_workers):
            a, b = ctx.Pipe()
            seeds = [seed * 100000 + w * envs_per_worker + k for k in range(envs_per_worker)]
            p = ctx.Process(target=_worker, args=(b, seeds, env_kw), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns])

    def step(self, actions):
        for w, c in enumerate(self.conns):
            c.send(("step", actions[w * self.K:(w + 1) * self.K]))
        out = [c.recv() for c in self.conns]
        obs = np.concatenate([o[0] for o in out])
        rew = np.concatenate([o[1] for o in out])
        term = np.concatenate([o[2] for o in out])
        trunc = np.concatenate([o[3] for o in out])
        fin = np.concatenate([o[4] for o in out])
        eps = [e for o in out for e in o[5]]
        return obs, rew, term, trunc, fin, eps

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=2)
