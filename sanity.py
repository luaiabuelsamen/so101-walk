"""Physics sanity check before RL.

1. Reset/settle: does the unclamped base stand, what touches the table.
2. Feasibility vs torque: CEM-optimize an open-loop sinusoidal gait (no learning, no feedback)
   at several servo torque limits. If even an optimized open-loop gait cannot move the base at a
   given torque, RL is unlikely to either. Then re-evaluate each best gait under domain randomization.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from so101walk.env import SO101WalkEnv

JOINTS_USED = [1, 2, 3, 5]  # lift, elbow, wrist_flex, gripper (pan/roll held at 0)


def gait_action(p, t):
    f = 0.25 + 2.75 / (1 + np.exp(-p[-1]))  # 0.25..3 Hz
    a = np.zeros(6)
    for k, j in enumerate(JOINTS_USED):
        o, A, ph = p[3 * k: 3 * k + 3]
        a[j] = np.tanh(o) + np.tanh(A) * np.sin(2 * np.pi * f * t + ph)
    return np.clip(a, -1, 1)


def rollout(args):
    p, torque, randomize, seed, mode = args
    env = SO101WalkEnv(seed=seed, torque=torque, randomize=randomize, mode=mode)
    env.reset()
    for t in range(env.T):
        _, _, term, trunc, _ = env.step(gait_action(p, t * env.ctrl_dt))
        if term:
            break
    return env.distance(), env.flipped


def cem(pool, torque, mode, iters=20, pop=64, elite=8, seed=0):
    rng = np.random.default_rng(seed)
    dim = 3 * len(JOINTS_USED) + 1
    mu, sd = np.zeros(dim), np.full(dim, 1.0)
    best = (-1e9, None)
    for it in range(iters):
        P = mu + sd * rng.standard_normal((pop, dim))
        res = pool.map(rollout, [(p, torque, False, 0, mode) for p in P])
        fit = np.array([dist - (1.0 if fl else 0.0) for dist, fl in res])
        idx = np.argsort(-fit)[:elite]
        mu, sd = P[idx].mean(0), P[idx].std(0) + 0.05
        if fit[idx[0]] > best[0]:
            best = (fit[idx[0]], P[idx[0]].copy())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="upright")
    ap.add_argument("--torques", default="0.5,0.75,1.0,1.5,2.94")
    ap.add_argument("--out", default="results/sanity")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    env = SO101WalkEnv(seed=0, randomize=False, mode=a.mode)
    env.reset()
    d = env.d
    print(f"[settle] base up-z={env.base_up():.3f} base pos={d.qpos[:3].round(4)} ncon={d.ncon}")
    names = set()
    for i in range(d.ncon):
        c = d.contact[i]
        names.add(tuple(sorted([env.m.geom(c.geom1).name or f"g{c.geom1}", env.m.geom(c.geom2).name or f"g{c.geom2}"])))
    print("[settle] contact pairs:", names)
    # hold still for 10 s: base must not drift
    for _ in range(env.T):
        env.step(np.zeros(6))
    print(f"[hold] drift over 10 s with zero action: {env.distance()*100:.2f} cm, flipped={env.flipped}")

    summary = {}
    with mp.Pool(8) as pool:
        for tq in [float(x) for x in a.torques.split(",")]:
            fit, p = cem(pool, tq, a.mode)
            res = pool.map(rollout, [(p, tq, True, 1000 + s, a.mode) for s in range(32)])
            dist = np.array([r[0] for r in res]); fl = np.array([r[1] for r in res])
            summary[tq] = dict(nominal_cm=100 * float(fit), rand_mean_cm=100 * float(dist.mean()),
                               rand_std_cm=100 * float(dist.std()), rand_min_cm=100 * float(dist.min()),
                               flip_rate=float(fl.mean()), params=p.tolist())
            print(f"[cem] torque {tq:.2f} N*m: nominal {100*fit:6.2f} cm/10s | randomized "
                  f"{100*dist.mean():6.2f} +- {100*dist.std():5.2f} cm (min {100*dist.min():.2f}), flips {fl.mean():.2f}",
                  flush=True)
    json.dump(summary, open(os.path.join(a.out, f"cem_{a.mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
