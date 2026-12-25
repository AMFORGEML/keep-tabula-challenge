#!/usr/bin/env python3
"""
The KEEP-TABULA Challenge — Live Head-to-Head Arena vs KEEP-WMET (WebSocket)
=============================================================================
Connect ANY local model (PPO, SAC, Dreamer, Transformer, custom agent) directly
against a brand-new KEEP-WMET instance hosted privately on Ameforge's server:

  • KEEP-WMET starts from 100% random weights (Point 0) for every session and
    LEARNS LIVE from every point played during the match.
  • Your local model may ALSO learn live during the match via `observe(...)`.
  • Single persistent WebSocket connection: wss://api.ameforge.tech/v1/arena/tabula/ws
    (no API key required; server receives only state & reward and returns only action).
  • Strictly fair physics: identical max speed (2.4 vs 2.4 m/s), mirrored 10-D
    observations, alternating serves, Timeout = DRAW (0 free points).

Install dependency:
    pip install numpy websockets

Usage:
    python arena_vs_keep.py --agent expert --points 300
    python arena_vs_keep.py --agent follower --points 300
    python arena_vs_keep.py --agent random --points 300
"""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
import sys
import time
import numpy as np
import websockets

from env_pingpong_3d import TABLE_HW, TABLE_HL, NET_H, GRAV, DT, PADDLE_R, AGENT_VMAX

DEFAULT_WS_URL = "wss://api.ameforge.tech/v1/arena/tabula/ws"


class HeadToHeadPingPong3DEnv:
    """
    Symmetric 3D Ping-Pong Arena where Challenger (z = +TABLE_HL) plays
    directly against live-learning KEEP-WMET (z = -TABLE_HL) at equal speed (2.4 m/s).
    """

    def __init__(self, seed: int = 2026):
        self.rng = np.random.default_rng(seed)
        self.reset_point()

    def reset_point(self, server: str = "challenger"):
        self.keep_x = float(self.rng.uniform(-0.25, 0.25))
        self.chal_x = float(self.rng.uniform(-0.25, 0.25))
        if server == "challenger":
            self.bx, self.by, self.bz = self.chal_x, 0.32, 1.28
            tgt_x = float(self.rng.uniform(-0.60, 0.60))
            ft = float(self.rng.uniform(0.58, 0.76))
            self.bvx = (tgt_x - self.bx) / ft
            self.bvz = (-TABLE_HL - self.bz) / ft
            tb = ft * 0.68
            self.bvy = (0.02 - self.by - 0.5 * GRAV * tb * tb) / tb
            self.last_hitter = "challenger"
        else:
            self.bx, self.by, self.bz = self.keep_x, 0.32, -1.28
            tgt_x = float(self.rng.uniform(-0.60, 0.60))
            ft = float(self.rng.uniform(0.58, 0.76))
            self.bvx = (tgt_x - self.bx) / ft
            self.bvz = (TABLE_HL - self.bz) / ft
            tb = ft * 0.68
            self.bvy = (0.02 - self.by - 0.5 * GRAV * tb * tb) / tb
            self.last_hitter = "keep"

        self.bounces_keep = 0
        self.bounces_chal = 0
        self.rally_hits = 0
        self.t_step = 0
        return self.obs_for_keep(), self.obs_for_challenger()

    def obs_for_keep(self) -> list[float]:
        return [
            float(self.bx / TABLE_HW), float(self.by / 0.8), float(self.bz / TABLE_HL),
            float(self.bvx / 4.0), float(self.bvy / 5.0), float(self.bvz / 6.0),
            float(self.keep_x / TABLE_HW), float(self.chal_x / TABLE_HW),
            1.0 if self.bvz < 0 else -1.0, 1.0,
        ]

    def obs_for_challenger(self) -> np.ndarray:
        """Exact mirror-symmetric 10-D observation from Challenger's side (x & z flipped)."""
        return np.array([
            -self.bx / TABLE_HW, self.by / 0.8, -self.bz / TABLE_HL,
            -self.bvx / 4.0, self.bvy / 5.0, -self.bvz / 6.0,
            -self.chal_x / TABLE_HW, -self.keep_x / TABLE_HW,
            1.0 if self.bvz > 0 else -1.0, 1.0,
        ], dtype=np.float32)

    def step(self, keep_act: np.ndarray, chal_act_mirrored: np.ndarray):
        k_move = float(np.clip(keep_act[0], -1.0, 1.0))
        k_aim = float(np.clip(keep_act[1], -1.0, 1.0))
        c_move = float(np.clip(-chal_act_mirrored[0], -1.0, 1.0))
        c_aim = float(np.clip(-chal_act_mirrored[1], -1.0, 1.0))
        self.t_step += 1

        prev_k_dist = abs(self.bx - self.keep_x)
        prev_c_dist = abs(self.bx - self.chal_x)
        self.keep_x = float(np.clip(self.keep_x + k_move * AGENT_VMAX * DT, -TABLE_HW * 1.05, TABLE_HW * 1.05))
        self.chal_x = float(np.clip(self.chal_x + c_move * AGENT_VMAX * DT, -TABLE_HW * 1.05, TABLE_HW * 1.05))
        new_k_dist = abs(self.bx - self.keep_x)
        new_c_dist = abs(self.bx - self.chal_x)

        prev_z = self.bz
        for _ in range(2):
            dt_s = DT / 2.0
            self.bvy += GRAV * dt_s
            self.bx += self.bvx * dt_s
            self.by += self.bvy * dt_s
            self.bz += self.bvz * dt_s
            if self.by <= 0.02 and self.bvy < 0 and abs(self.bx) <= TABLE_HW and abs(self.bz) <= TABLE_HL:
                self.by = 0.02
                self.bvy = -self.bvy * 0.84
                if self.bz < 0:
                    self.bounces_keep += 1
                else:
                    self.bounces_chal += 1

        # Symmetric step shaping rewards for both agents
        r_keep = 0.04 * (prev_k_dist - new_k_dist) if self.bvz < 0 else 0.0
        r_chal = 0.04 * (prev_c_dist - new_c_dist) if self.bvz > 0 else 0.0

        if (prev_z < 0 <= self.bz) or (prev_z > 0 >= self.bz):
            if self.by < NET_H * 0.72:
                winner = "challenger" if self.last_hitter == "keep" else "keep"
                r_keep += 1.5 if winner == "keep" else -1.0
                r_chal += 1.5 if winner == "challenger" else -1.0
                return r_keep, r_chal, True, winner, {"reason": "net", "rally": self.rally_hits}

        if self.bvz < 0 and self.bz <= (-TABLE_HL + 0.12) and abs(self.bx - self.keep_x) <= PADDLE_R:
            aim_x = float(np.clip(k_aim * (TABLE_HW * 0.90), -TABLE_HW * 0.90, TABLE_HW * 0.90))
            cent = max(0.0, 1.0 - abs(self.bx - self.keep_x) / PADDLE_R)
            ft = 0.42 + 0.22 * (1.0 - cent)
            self.bvx = (aim_x - self.bx) / ft
            self.bvz = (TABLE_HL - self.bz) / ft
            tb = ft * 0.65
            self.bvy = (0.02 - self.by - 0.5 * GRAV * tb * tb) / tb
            self.last_hitter = "keep"
            self.bounces_keep = self.bounces_chal = 0
            self.rally_hits += 1
            r_keep += 0.55

        if self.bvz > 0 and self.bz >= (TABLE_HL - 0.12) and abs(self.bx - self.chal_x) <= PADDLE_R:
            aim_x = float(np.clip(c_aim * (TABLE_HW * 0.90), -TABLE_HW * 0.90, TABLE_HW * 0.90))
            cent = max(0.0, 1.0 - abs(self.bx - self.chal_x) / PADDLE_R)
            ft = 0.42 + 0.22 * (1.0 - cent)
            self.bvx = (aim_x - self.bx) / ft
            self.bvz = (-TABLE_HL - self.bz) / ft
            tb = ft * 0.65
            self.bvy = (0.02 - self.by - 0.5 * GRAV * tb * tb) / tb
            self.last_hitter = "challenger"
            self.bounces_keep = self.bounces_chal = 0
            self.rally_hits += 1
            r_chal += 0.55

        if self.bz < -TABLE_HL - 0.18:
            return r_keep - 1.0, r_chal + 1.8, True, "challenger", {"reason": "keep_miss", "rally": self.rally_hits}
        if self.bz > TABLE_HL + 0.18:
            winner = "keep" if self.bounces_chal >= 1 else "challenger"
            r_keep += 1.8 if winner == "keep" else -1.0
            r_chal += 1.8 if winner == "challenger" else -1.0
            return r_keep, r_chal, True, winner, {"reason": "chal_miss" if winner == "keep" else "keep_out", "rally": self.rally_hits}
        if self.by < -0.25 or abs(self.bx) > TABLE_HW + 0.45:
            winner = "challenger" if self.last_hitter == "keep" else "keep"
            r_keep += 1.2 if winner == "keep" else -1.0
            r_chal += 1.2 if winner == "challenger" else -1.0
            return r_keep, r_chal, True, winner, {"reason": "out", "rally": self.rally_hits}
        if self.t_step > 450:
            return r_keep, r_chal, True, "draw", {"reason": "draw_timeout", "rally": self.rally_hits}
        return r_keep, r_chal, False, None, {"rally": self.rally_hits}


class SimpleBallFollower:
    """Simple baseline rule: follows ball X and returns straight."""
    def act(self, obs: np.ndarray) -> np.ndarray:
        bx, my_x = obs[0] * TABLE_HW, obs[6] * TABLE_HW
        move = float(np.clip((bx - my_x) / (AGENT_VMAX * DT), -1.0, 1.0))
        return np.array([move, 0.0], dtype=np.float32)

    def observe(self, obs, act, rew, next_obs, done):
        pass


class ScriptedExpertChallenger:
    """Equal-speed (2.4 m/s) analytical intercept + cross-court aim."""
    def act(self, obs: np.ndarray) -> np.ndarray:
        bx, bz, bvx, bvz, my_x, opp_x = obs[0] * TABLE_HW, obs[2] * TABLE_HL, obs[3] * 4.0, obs[5] * 6.0, obs[6] * TABLE_HW, obs[7] * TABLE_HW
        if bvz < -0.2:
            t_arr = max(0.0, (-TABLE_HL - bz) / bvz)
            pred_x = float(np.clip(bx + bvx * t_arr, -TABLE_HW * 0.95, TABLE_HW * 0.95))
        else:
            pred_x = 0.0
        move = float(np.clip((pred_x - my_x) / (AGENT_VMAX * DT), -1.0, 1.0))
        aim = float(np.clip(-opp_x * 0.65 / (TABLE_HW * 0.90), -0.9, 0.9))
        return np.array([move, aim], dtype=np.float32)

    def observe(self, obs, act, rew, next_obs, done):
        pass


class RandomChallenger:
    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.random.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)

    def observe(self, obs, act, rew, next_obs, done):
        pass


async def run_live_match(challenger, points: int = 300, ws_url: str = DEFAULT_WS_URL):
    env = HeadToHeadPingPong3DEnv(seed=2026)
    sc_keep = sc_chal = draws = 0
    rallies: list[int] = []
    rtts_ms: list[float] = []
    keep_last50: deque[float] = deque(maxlen=50)

    print(f"=== LIVE TABULA RASA DUEL: {challenger.__class__.__name__} vs Live-Learning KEEP-WMET ===")
    print(f"    WebSocket: {ws_url}")
    print(f"    Match length: {points} points (~{max(1, round(points / 15))} min). KEEP starts from 100% random weights,")
    print("    so expect it to lose most early points before you see its win rate climb.\n")

    try:
        async with websockets.connect(ws_url, open_timeout=10, ping_interval=20, ping_timeout=20) as ws:
            for pt in range(1, points + 1):
                server = "challenger" if pt % 2 == 1 else "keep"
                k_obs, c_obs = env.reset_point(server=server)
                r_keep = 0.0
                while True:
                    t0 = time.perf_counter()
                    await ws.send(json.dumps({"obs": k_obs, "reward": r_keep, "done": False}))
                    resp = json.loads(await ws.recv())
                    rtts_ms.append((time.perf_counter() - t0) * 1000.0)
                    k_act = np.array(resp["action"], dtype=np.float32)

                    c_act = challenger.act(c_obs)
                    r_keep, r_chal, done, winner, info = env.step(k_act, c_act)
                    next_k_obs, next_c_obs = env.obs_for_keep(), env.obs_for_challenger()
                    challenger.observe(c_obs, c_act, r_chal, next_c_obs, done)
                    k_obs, c_obs = next_k_obs, next_c_obs

                    if done:
                        # Send terminal transition so KEEP-WMET updates live on this point!
                        await ws.send(json.dumps({"obs": k_obs, "reward": r_keep, "done": True}))
                        await ws.recv()
                        if winner == "keep":
                            sc_keep += 1
                            keep_last50.append(1.0)
                        elif winner == "challenger":
                            sc_chal += 1
                            keep_last50.append(0.0)
                        else:
                            draws += 1
                        rallies.append(info["rally"])
                        wr50 = 100.0 * sum(keep_last50) / max(1, len(keep_last50))
                        print(
                            f"  Point {pt:3d}/{points} | Winner: {winner:10s} ({info['reason']}, rally={info['rally']}) "
                            f"| Score KEEP {sc_keep} - {sc_chal} {challenger.__class__.__name__} "
                            f"| KEEP last-50 WR: {wr50:5.1f}%",
                            flush=True,
                        )
                        break
    except websockets.exceptions.ConnectionClosed as exc:
        reason = (exc.reason or "").lower()
        if exc.code == 1013 or "full" in reason or "busy" in reason or "ip_limit" in reason:
            if "ip_limit" in reason:
                print("Arena full, please retry in a few minutes (only 1 active session per IP is allowed).")
            else:
                print("Arena full, please retry in a few minutes")
            return
        if sc_keep + sc_chal + draws == 0:
            print("Arena full, please retry in a few minutes")
            return
        print(f"\nSession ended early ({exc.code}).")
    except Exception:
        print("Arena full, please retry in a few minutes")
        return

    avg_rtt = float(np.mean(rtts_ms)) if rtts_ms else 0.0
    wr50 = 100.0 * sum(keep_last50) / max(1, len(keep_last50))
    print(
        f"\n=== FINAL ({sc_keep + sc_chal + draws} pts) | KEEP-WMET {sc_keep} - {sc_chal} {challenger.__class__.__name__} "
        f"(draws={draws}) | KEEP last-50 WR={wr50:.1f}% | Avg Rally={np.mean(rallies) if rallies else 0.0:.2f} | Avg WS RTT={avg_rtt:.1f} ms ==="
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["follower", "expert", "random"], default="expert")
    p.add_argument("--points", type=int, default=300)
    p.add_argument("--ws-url", default=DEFAULT_WS_URL)
    args = p.parse_args()
    agents = {
        "follower": SimpleBallFollower(),
        "expert": ScriptedExpertChallenger(),
        "random": RandomChallenger(),
    }
    asyncio.run(run_live_match(agents[args.agent], points=args.points, ws_url=args.ws_url))
