"""PPO (CleanRL-style, torch) on the multiprocess MuJoCo SO-101 walking env."""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from so101walk.policy import ActorCritic, RunningNorm
from so101walk.vec import VecEnv
from so101walk.env import SO101WalkEnv

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="upright_t1.5")
ap.add_argument("--mode", default="upright")
ap.add_argument("--torque", type=float, default=1.5)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--envs_per_worker", type=int, default=32)
ap.add_argument("--horizon", type=int, default=64)
ap.add_argument("--total_steps", type=float, default=100e6)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--gamma", type=float, default=0.99)
ap.add_argument("--lam", type=float, default=0.95)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--minibatches", type=int, default=8)
ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--ent", type=float, default=0.0)
ap.add_argument("--init_log_std", type=float, default=-1.0)
ap.add_argument("--no_randomize", action="store_true")
ap.add_argument("--w_rate", type=float, default=0.02)
ap.add_argument("--w_torque", type=float, default=0.002)
ap.add_argument("--flip_penalty", type=float, default=50.0)
ap.add_argument("--w_yaw", type=float, default=0.0)
ap.add_argument("--w_lat", type=float, default=0.0)
ap.add_argument("--act_filter_hz", type=float, default=0.0)
ap.add_argument("--w_alive", type=float, default=0.05)
ap.add_argument("--flip_up", type=float, default=0.3)
ap.add_argument("--phase_hz", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", default="")
ap.add_argument("--lat_max", type=int, default=2)
args = ap.parse_args()

run_dir = os.path.join("runs", args.name)
os.makedirs(run_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(run_dir, "config.json"), "w"), indent=1)
env_kw = dict(mode=args.mode, torque=args.torque, randomize=not args.no_randomize,
              w_rate=args.w_rate, w_torque=args.w_torque, flip_penalty=args.flip_penalty,
              phase_hz=args.phase_hz, flip_up=args.flip_up, w_alive=args.w_alive,
              w_yaw=args.w_yaw, w_lat=args.w_lat, act_filter_hz=args.act_filter_hz, latency=(1, args.lat_max))
json.dump(env_kw, open(os.path.join(run_dir, "env_kw.json"), "w"), indent=1)

torch.manual_seed(args.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
venv = VecEnv(args.workers, args.envs_per_worker, seed=args.seed, **env_kw)
N, H = venv.n, args.horizon
od, ad = SO101WalkEnv(**env_kw).obs_dim, SO101WalkEnv.act_dim
ac = ActorCritic(od, ad, args.init_log_std).to(dev)
opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)
onorm = RunningNorm(od)
ret_rms = RunningNorm(1)
step0 = 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev, weights_only=False)
    ac.load_state_dict(ck["model"])
    onorm.load(ck["obs_norm"])
    ret_rms.load(ck["ret_norm"])
    step0 = ck.get("steps", 0)

raw = venv.reset()
onorm.update(raw)
ret_acc = np.zeros(N)

buf_o = torch.zeros(H, N, od, device=dev)
buf_a = torch.zeros(H, N, ad, device=dev)
buf_lp = torch.zeros(H, N, device=dev)
buf_r = torch.zeros(H, N, device=dev)
buf_d = torch.zeros(H, N, device=dev)
buf_v = torch.zeros(H, N, device=dev)

log_f = open(os.path.join(run_dir, "log.csv"), "a")
logw = csv.writer(log_f)
logw.writerow(["steps", "time", "dist_cm_mean", "dist_cm_std", "flip_rate", "ep_len", "n_eps", "std", "vloss", "lr"])
eps_hist = []
t0 = time.time()
n_iters = int(args.total_steps // (N * H))
steps = step0
best = -1e9
for it in range(n_iters):
    frac = 1.0 - it / n_iters
    for g in opt.param_groups:
        g["lr"] = args.lr * max(frac, 0.1)
    for t in range(H):
        o = torch.as_tensor(onorm(raw), device=dev)
        with torch.no_grad():
            dist = ac.dist(o)
            a = dist.sample()
            lp = dist.log_prob(a).sum(-1)
            v = ac.value(o)
        raw2, r, term, trunc, fin, eps = venv.step(a.cpu().numpy())
        # bootstrap truncated episodes with V(final obs)
        if trunc.any():
            with torch.no_grad():
                vf = ac.value(torch.as_tensor(onorm(fin[trunc]), device=dev)).cpu().numpy()
            # value is in normalized-reward units; convert raw reward accordingly below
            r = r.copy()
            r[trunc] += args.gamma * vf * np.sqrt(ret_rms.var[0] + 1e-8)
        ret_acc = ret_acc * args.gamma + r
        ret_rms.update(ret_acc[:, None])
        done = term | trunc
        ret_acc[done] = 0
        buf_o[t], buf_a[t], buf_lp[t], buf_v[t] = o, a, lp, v
        buf_r[t] = torch.as_tensor(r / np.sqrt(ret_rms.var[0] + 1e-8), device=dev).clamp(-10, 10)
        buf_d[t] = torch.as_tensor(done.astype(np.float32), device=dev)
        onorm.update(raw2)
        raw = raw2
        eps_hist.extend(eps)
    steps += N * H
    with torch.no_grad():
        nv = ac.value(torch.as_tensor(onorm(raw), device=dev))
        adv = torch.zeros_like(buf_r)
        last = torch.zeros(N, device=dev)
        for t in reversed(range(H)):
            nextv = nv if t == H - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + args.gamma * nextv * nonterm - buf_v[t]
            last = delta + args.gamma * args.lam * nonterm * last
            adv[t] = last
        rets = adv + buf_v
    bo, ba, blp = buf_o.reshape(-1, od), buf_a.reshape(-1, ad), buf_lp.reshape(-1)
    badv, bret = adv.reshape(-1), rets.reshape(-1)
    B = bo.shape[0]
    mb = B // args.minibatches
    for ep in range(args.epochs):
        perm = torch.randperm(B, device=dev)
        for k in range(args.minibatches):
            idx = perm[k * mb:(k + 1) * mb]
            d = ac.dist(bo[idx])
            lp = d.log_prob(ba[idx]).sum(-1)
            ratio = (lp - blp[idx]).exp()
            A = badv[idx]
            A = (A - A.mean()) / (A.std() + 1e-8)
            pl = -torch.min(ratio * A, ratio.clamp(1 - args.clip, 1 + args.clip) * A).mean()
            vl = 0.5 * ((ac.value(bo[idx]) - bret[idx]) ** 2).mean()
            loss = pl + 0.5 * vl - args.ent * d.entropy().sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        ac.log_std.clamp_(-2.5, 0.5)
    if it % 5 == 0 or it == n_iters - 1:
        recent = eps_hist[-512:]
        eps_hist = recent
        if recent:
            dd = np.array([e["dist"] for e in recent]) * 100
            fl = np.mean([e["flipped"] for e in recent])
            el = np.mean([e["len"] for e in recent])
        else:
            dd, fl, el = np.zeros(1), 0, 0
        el_t = time.time() - t0
        row = [steps, round(el_t), round(dd.mean(), 2), round(dd.std(), 2), round(fl, 3), round(el, 1), len(recent),
               round(float(ac.log_std.exp().mean()), 3), round(float(vl), 4), opt.param_groups[0]["lr"]]
        logw.writerow(row)
        log_f.flush()
        print(f"it {it} steps {steps/1e6:.1f}M t {el_t/60:.1f}m sps {(steps-step0)/el_t:.0f} | dist {dd.mean():.1f}+-{dd.std():.1f} cm "
              f"flip {fl:.2f} len {el:.0f} | std {row[7]} vloss {row[8]}", flush=True)
        ck = dict(model=ac.state_dict(), obs_norm=onorm.state(), ret_norm=ret_rms.state(), steps=steps,
                  env_kw=env_kw, args=vars(args))
        torch.save(ck, os.path.join(run_dir, "latest.pt"))
        score = dd.mean() - 100 * fl
        if len(recent) >= 128 and score > best:
            best = score
            torch.save(ck, os.path.join(run_dir, "best.pt"))
        if it % 100 == 0:
            torch.save(ck, os.path.join(run_dir, f"ckpt_{steps//1000000:04d}M.pt"))
venv.close()
