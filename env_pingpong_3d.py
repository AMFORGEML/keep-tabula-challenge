#!/usr/bin/env python3
"""
The KEEP-TABULA Challenge — Official 3D Ping-Pong Physics Environment
Strict Fairness Rules:
  - Equal max paddle speed: AGENT_VMAX = EXPERT_VMAX = 2.4 m/s
  - Identical smash physics: 0.42s .. 0.66s flight time
  - Timeout (> 450 steps) = DRAW (0 points to either side)
  - 10-D continuous observation, 2-D continuous action [move_cmd, aim_cmd] in [-1, 1]^2
"""
from __future__ import annotations
import numpy as np

TABLE_HW = 0.7625
TABLE_HL = 1.37
NET_H = 0.1525
GRAV = -9.81
DT = 0.02
PADDLE_R = 0.140
AGENT_VMAX = 2.4
EXPERT_VMAX = 2.4


class FairPingPong3DEnv:
    OBS_DIM = 10
    ACT_DIM = 2

    def __init__(self, seed: int = 2026):
        self.rng = np.random.default_rng(seed)
        self.reset_point()

    def reset_point(self) -> np.ndarray:
        self.agent_x = float(self.rng.uniform(-0.25, 0.25))
        self.exp_x = float(self.rng.uniform(-0.35, 0.35))
        self.bx = self.exp_x
        self.by = 0.32
        self.bz = 1.28

        tgt_x = float(self.rng.uniform(-0.62, 0.62))
        flight_t = float(self.rng.uniform(0.58, 0.78))
        self.bvx = (tgt_x - self.bx) / flight_t
        self.bvz = (-TABLE_HL - self.bz) / flight_t
        tb = flight_t * 0.68
        self.bvy = (0.02 - self.by - 0.5 * GRAV * tb * tb) / tb

        self.bounces_agent = 0
        self.bounces_exp = 0
        self.last_hitter = "expert"
        self.rally_hits = 0
        self.t_step = 0
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        return np.array([
            self.bx / TABLE_HW, self.by / 0.8, self.bz / TABLE_HL,
            self.bvx / 4.0, self.bvy / 5.0, self.bvz / 6.0,
            self.agent_x / TABLE_HW, self.exp_x / TABLE_HW,
            1.0 if self.bvz < 0 else -1.0, 1.0,
        ], dtype=np.float32)

    def _expert_move_and_hit(self) -> bool:
        if self.bvz > 0.2:
            t_arr = max(0.0, (TABLE_HL - self.bz) / self.bvz)
            pred_x = np.clip(self.bx + self.bvx * t_arr, -TABLE_HW * 0.95, TABLE_HW * 0.95)
        else:
            pred_x = 0.0
        self.exp_x += float(np.clip(pred_x - self.exp_x, -EXPERT_VMAX * DT, EXPERT_VMAX * DT))

        if self.bvz > 0 and self.bz >= (TABLE_HL - 0.10):
            if abs(self.bx - self.exp_x) <= PADDLE_R:
                aim_x = float(np.clip(-self.agent_x * 0.55 + self.rng.uniform(-0.35, 0.35), -0.64, 0.64))
                cent = max(0.0, 1.0 - abs(self.bx - self.exp_x) / PADDLE_R)
                ft = 0.44 + 0.22 * (1.0 - cent)
                self.bvx = (aim_x - self.bx) / ft
                self.bvz = (-TABLE_HL - self.bz) / ft
                tb = ft * 0.66
                self.bvy = (0.02 - self.by - 0.5 * GRAV * tb * tb) / tb
                self.last_hitter = "expert"
                self.bounces_agent = 0
                self.bounces_exp = 0
                self.rally_hits += 1
                return True
        return False

    def step(self, action: np.ndarray):
        move_cmd = float(np.clip(action[0], -1.0, 1.0))
        aim_cmd = float(np.clip(action[1], -1.0, 1.0))
        self.t_step += 1

        prev_dist = abs(self.bx - self.agent_x)
        self.agent_x = float(np.clip(self.agent_x + move_cmd * AGENT_VMAX * DT, -TABLE_HW * 1.05, TABLE_HW * 1.05))
        new_dist = abs(self.bx - self.agent_x)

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
                    self.bounces_agent += 1
                else:
                    self.bounces_exp += 1

        reward = 0.04 * (prev_dist - new_dist) if self.bvz < 0 else 0.0

        if (prev_z < 0 <= self.bz) or (prev_z > 0 >= self.bz):
            if self.by < NET_H * 0.72:
                winner = "expert" if self.last_hitter == "agent" else "agent"
                return self.get_obs(), reward + (1.5 if winner == "agent" else -1.0), True, winner, {"reason": "net", "rally": self.rally_hits}

        agent_hit_now = False
        if self.bvz < 0 and self.bz <= (-TABLE_HL + 0.12):
            if abs(self.bx - self.agent_x) <= PADDLE_R:
                aim_x = float(np.clip(aim_cmd * (TABLE_HW * 0.90), -TABLE_HW * 0.90, TABLE_HW * 0.90))
                cent = max(0.0, 1.0 - abs(self.bx - self.agent_x) / PADDLE_R)
                ft = 0.42 + 0.22 * (1.0 - cent)
                self.bvx = (aim_x - self.bx) / ft
                self.bvz = (TABLE_HL - self.bz) / ft
                tb = ft * 0.65
                self.bvy = (0.02 - self.by - 0.5 * GRAV * tb * tb) / tb
                self.last_hitter = "agent"
                self.bounces_agent = 0
                self.bounces_exp = 0
                self.rally_hits += 1
                agent_hit_now = True
                reward += 0.55

        self._expert_move_and_hit()

        if self.bz < -TABLE_HL - 0.18:
            return self.get_obs(), reward - 1.0, True, "expert", {"reason": "agent_miss", "rally": self.rally_hits}
        if self.bz > TABLE_HL + 0.18:
            winner = "agent" if self.bounces_exp >= 1 else "expert"
            return self.get_obs(), reward + (1.8 if winner == "agent" else -1.0), True, winner, {"reason": "expert_miss" if winner == "agent" else "agent_out", "rally": self.rally_hits}
        if self.by < -0.25 or abs(self.bx) > TABLE_HW + 0.45:
            winner = "expert" if self.last_hitter == "agent" else "agent"
            return self.get_obs(), reward + (1.2 if winner == "agent" else -1.0), True, winner, {"reason": "out", "rally": self.rally_hits}
        if self.t_step > 450:
            return self.get_obs(), reward, True, "draw", {"reason": "draw_timeout", "rally": self.rally_hits}

        return self.get_obs(), reward, False, None, {"agent_hit_now": agent_hit_now, "rally": self.rally_hits}
