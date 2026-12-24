#!/usr/bin/env python3
"""
Standard On-Policy PPO Baseline for the KEEP-TABULA Challenge.
Demonstrates why noisy trial-and-error policy gradients struggle under single-stream Tabula Rasa conditions.
"""
from __future__ import annotations
import argparse
import time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from env_pingpong_3d import FairPingPong3DEnv

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PPOActorCritic(nn.Module):
    def __init__(self, obs_dim=10, act_dim=2, h=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.mu = nn.Linear(h, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        self.v = nn.Linear(h, 1)

    def forward(self, x):
        z = self.body(x)
        return torch.tanh(self.mu(z)), self.log_std.exp().expand_as(self.mu(z)), self.v(z).squeeze(-1)


def run_ppo(points: int = 500, seed: int = 2026):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = FairPingPong3DEnv(seed=seed)
    net = PPOActorCritic().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)

    buf_s, buf_a, buf_lp, buf_r, buf_d, buf_v = [], [], [], [], [], []
    recent_w, recent_r = deque(maxlen=20), deque(maxlen=20)
    score_a = score_e = draws = total_hits = 0
    milestones = {}
    t0 = time.time()

    for pt in range(1, points + 1):
        obs = env.reset_point()
        while True:
            st = torch.tensor(obs, device=DEV).unsqueeze(0)
            with torch.no_grad():
                mu, std, val = net(st)
                dist = torch.distributions.Normal(mu, std)
                act = dist.sample().clamp(-1.0, 1.0)
                lp = dist.log_prob(act).sum(-1)
            a_np = act.squeeze(0).cpu().numpy()
            nobs, rew, done, winner, info = env.step(a_np)
            if info.get("agent_hit_now"):
                total_hits += 1
            buf_s.append(obs); buf_a.append(a_np); buf_lp.append(float(lp))
            buf_r.append(rew); buf_d.append(float(done)); buf_v.append(float(val))
            obs = nobs
            if done:
                if winner == "agent":
                    score_a += 1; recent_w.append(1.0)
                elif winner == "expert":
                    score_e += 1; recent_w.append(0.0)
                else:
                    draws += 1; recent_w.append(0.0)
                recent_r.append(info.get("rally", 0))
                break

        # PPO update every 8 points
        if pt % 8 == 0 and len(buf_s) >= 32:
            returns, advs = [], []
            G = 0.0
            for r, d in zip(reversed(buf_r), reversed(buf_d)):
                G = r + 0.98 * G * (1.0 - d)
                returns.insert(0, G)
            S = torch.tensor(np.array(buf_s), dtype=torch.float32, device=DEV)
            A = torch.tensor(np.array(buf_a), dtype=torch.float32, device=DEV)
            OLD_LP = torch.tensor(buf_lp, dtype=torch.float32, device=DEV)
            RET = torch.tensor(returns, dtype=torch.float32, device=DEV)
            V_OLD = torch.tensor(buf_v, dtype=torch.float32, device=DEV)
            ADV = RET - V_OLD
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-6)

            for _ in range(4):
                mu, std, v = net(S)
                dist = torch.distributions.Normal(mu, std)
                lp = dist.log_prob(A).sum(-1)
                ratio = (lp - OLD_LP).exp()
                surr = torch.min(ratio * ADV, ratio.clamp(0.8, 1.2) * ADV)
                loss = -surr.mean() + 0.5 * F.mse_loss(v, RET) - 0.01 * dist.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            buf_s.clear(); buf_a.clear(); buf_lp.clear(); buf_r.clear(); buf_d.clear(); buf_v.clear()

        wr20 = 100.0 * sum(recent_w) / max(1, len(recent_w))
        ar20 = sum(recent_r) / max(1, len(recent_r))
        if "t1" not in milestones and total_hits >= 1:
            milestones["t1"] = {"pt": pt, "sec": round(time.time() - t0, 1)}
        if "t2" not in milestones and len(recent_r) >= 10 and ar20 >= 3.0:
            milestones["t2"] = {"pt": pt, "sec": round(time.time() - t0, 1)}
        if "t3" not in milestones and len(recent_w) >= 20 and wr20 >= 50.0:
            milestones["t3"] = {"pt": pt, "sec": round(time.time() - t0, 1)}

        if pt % 100 == 0 or pt == points:
            print(f"[PPO] pt {pt}/{points} | score {score_a}-{score_e} (draws={draws}) | wr20={wr20:.1f}% | avg_rally={ar20:.2f} | hits={total_hits}", flush=True)

    print(f"=== PPO DONE | Milestones: {milestones} ===")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--points", type=int, default=500)
    args = p.parse_args()
    run_ppo(points=args.points)
