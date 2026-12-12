"""Evaluate a trained policy over randomized 10 s episodes; render video + save qpos trajectories.

Usage:
  python eval.py runs/<name>/best.pt --episodes 64 --video
  python eval.py runs/<name>/best.pt --torque 1.0      # same policy, different servo torque limit
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np
import torch

from so101walk.env import SO101WalkEnv
from so101walk.policy import ActorCritic, RunningNorm


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    od = ck["model"]["pi.0.weight"].shape[1]
    ac = ActorCritic(od, SO101WalkEnv.act_dim)
    ac.load_state_dict(ck["model"])
    on = RunningNorm(od)
    on.load(ck["obs_norm"])
    return ac.eval(), on, ck["env_kw"]


def run_episode(ac, on, env, rec=None):
    o = env.reset()
    min_up, ret = 1.0, 0.0
    qs = []
    for t in range(env.T):
        with torch.no_grad():
            a = ac.pi(torch.as_tensor(on(o[None]))).numpy()[0]
        o, r, term, trunc, _ = env.step(a)
        ret += r
        min_up = min(min_up, env.base_up())
        qs.append(env.d.qpos.copy())
        if rec is not None:
            rec.capture()
        if term:
            break
    xy = env.base_xy() - env.x_start
    return dict(dist_cm=100 * env.distance(), lateral_cm=100 * float(xy[1]), flipped=env.flipped,
                min_up=float(min_up), max_tilt_deg=float(np.degrees(np.arccos(np.clip(min_up, -1, 1)))),
                steps=env.t, ret=ret, friction=env.params["friction"], latency=env.params["latency"],
                torque_scale_mean=float(env.params["torque_scale"].mean())), np.array(qs)


def _worker(args):
    path, env_kw, seeds = args
    torch.set_num_threads(1)
    ac, on, _ = load(path)
    out = []
    for s in seeds:
        env = SO101WalkEnv(seed=s, **env_kw)
        res, _ = run_episode(ac, on, env)
        out.append(res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--torque", type=float, default=None)
    ap.add_argument("--no_randomize", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--video_only", action="store_true")
    a = ap.parse_args()
    ac, on, env_kw = load(a.ckpt)
    env_kw = dict(env_kw)
    if a.torque is not None:
        env_kw["torque"] = a.torque
    env_kw["randomize"] = not a.no_randomize
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "eval")
    os.makedirs(out, exist_ok=True)
    tag = a.tag or f"t{env_kw['torque']}{'_nominal' if a.no_randomize else '_rand'}"

    if a.video_only:
        a.video = True
    seeds = [900000 + i for i in range(a.episodes)]
    chunks = [(a.ckpt, env_kw, seeds[i::8]) for i in range(8)]
    res = []
    if not a.video_only:
        with mp.get_context("fork").Pool(8) as pool:
            res = [r for rs in pool.map(_worker, chunks) for r in rs]
    else:
        res = None
    if res is not None:
        report(res, a, env_kw, out, tag)
    if a.video:
        render_videos(ac, on, env_kw, out, tag)


def report(res, a, env_kw, out, tag):
    d = np.array([r["dist_cm"] for r in res])
    fl = np.array([r["flipped"] for r in res])
    tilt = np.array([r["max_tilt_deg"] for r in res])
    summary = dict(ckpt=a.ckpt, env_kw=env_kw, episodes=len(res), dist_cm_mean=float(d.mean()),
                   dist_cm_std=float(d.std()), dist_cm_min=float(d.min()), dist_cm_p10=float(np.percentile(d, 10)),
                   dist_cm_median=float(np.median(d)), dist_cm_max=float(d.max()), flip_rate=float(fl.mean()),
                   max_tilt_deg_mean=float(tilt.mean()), max_tilt_deg_max=float(tilt.max()),
                   lateral_cm_abs_mean=float(np.mean([abs(r["lateral_cm"]) for r in res])))
    # worst episodes: what randomization they had
    order = np.argsort(d)
    summary["worst5"] = [res[i] for i in order[:5]]
    json.dump(dict(summary=summary, episodes=res), open(os.path.join(out, f"eval_{tag}.json"), "w"), indent=1)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summary.items()
                      if k not in ("worst5", "env_kw")}))


def render_videos(ac, on, env_kw, out, tag):
    if True:
        from so101walk.render import Recorder
        for name, rand, seed in [("nominal", False, 0), ("randomized", True, 4242)]:
            kw = dict(env_kw, randomize=rand, visual=True)
            env = SO101WalkEnv(seed=seed, **kw)
            rec = Recorder(env)
            r, _ = run_episode(ac, on, env, rec)
            rec.save(os.path.join(out, f"video_{tag}_{name}.mp4"), os.path.join(out, f"traj_{tag}_{name}.npz"),
                     friction=r["friction"], latency=r["latency"], dist_cm=r["dist_cm"])
            rec.close()
            print(f"[video] {name}: {r['dist_cm']:.1f} cm, flipped={r['flipped']}, max tilt {r['max_tilt_deg']:.0f} deg, "
                  f"friction {r['friction']:.2f}, latency {r['latency']}")


if __name__ == "__main__":
    main()
