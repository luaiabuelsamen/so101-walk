import numpy as np
import torch
import torch.nn as nn


class RunningNorm:
    def __init__(self, dim, clip=10.0):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4
        self.clip = clip

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)

    def state(self):
        return dict(mean=self.mean, var=self.var, count=self.count)

    def load(self, s):
        self.mean, self.var, self.count = s["mean"], s["var"], s["count"]


def mlp(i, o, h=256, out_std=1.0):
    layers = [nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o)]
    for l in layers:
        if isinstance(l, nn.Linear):
            nn.init.orthogonal_(l.weight, np.sqrt(2))
            nn.init.zeros_(l.bias)
    nn.init.orthogonal_(layers[-1].weight, out_std)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, init_log_std=-0.5):
        super().__init__()
        self.pi = mlp(obs_dim, act_dim, out_std=0.01)
        self.v = mlp(obs_dim, 1, out_std=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, obs):
        mu = self.pi(obs)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        return self.v(obs).squeeze(-1)
