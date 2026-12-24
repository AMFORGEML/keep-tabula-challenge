#!/usr/bin/env python3
"""
Standardized Evaluation Harness for the KEEP-TABULA Challenge.
Plug any custom agent implementing `act(obs) -> np.ndarray(2)` and `observe(s, a, r, ns, done)`.
"""
from __future__ import annotations
import argparse
import json
import time
from collections import deque
import numpy as np
from env_pingpong_3d import FairPingPong3DEnv


class RandomAgent:
    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.random.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)

    def observe(self, s, a, r, ns, done):
        pass


def evaluate(agent, points: int = 500, seed: int = 2026, out_json: str | None = None):
    env = FairPingPong3DEnv(seed=seed)
    recent_w, recent_r = deque(maxlen=20), deque(maxlen=20)
    score_a = score_e = draws = total_hits = 0
    peak_wr = 0.0
    milestones = {}
    t0 = time.time()

    for pt in range(1, points + 1):
        obs = env.reset_point()
        while True:
            act = agent.act(obs)
            nobs, rew, done, winner, info = env.step(act)
            agent.observe(obs, act, rew, nobs, done)
            if info.get("agent_hit_now"):
                total_hits += 1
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

        wr20 = 100.0 * sum(recent_w) / max(1, len(recent_w))
        ar20 = sum(recent_r) / max(1, len(recent_r))
        if len(recent_w) >= 20:
            peak_wr = max(peak_wr, wr20)
        if "t1" not in milestones and total_hits >= 1:
            milestones["t1"] = {"pt": pt, "sec": round(time.time() - t0, 1)}
        if "t2" not in milestones and len(recent_r) >= 10 and ar20 >= 3.0:
            milestones["t2"] = {"pt": pt, "sec": round(time.time() - t0, 1)}
        if "t3" not in milestones and len(recent_w) >= 20 and wr20 >= 50.0:
            milestones["t3"] = {"pt": pt, "sec": round(time.time() - t0, 1)}
        if "t4" not in milestones and len(recent_w) >= 20 and wr20 >= 70.0:
            milestones["t4"] = {"pt": pt, "sec": round(time.time() - t0, 1)}

    report = {
        "points": points,
        "score_agent": score_a,
        "score_expert": score_e,
        "draws": draws,
        "total_hits": total_hits,
        "peak_wr20_pct": round(peak_wr, 1),
        "milestones": milestones,
    }
    print(json.dumps(report, indent=2))
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="random")
    p.add_argument("--points", type=int, default=200)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    evaluate(RandomAgent(), points=args.points, out_json=args.out)
