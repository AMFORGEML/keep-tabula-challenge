# The KEEP-TABULA Challenge (`KEEP-WMET` Benchmark)

**Ameforge Research** — An open, strictly fair, **Tabula Rasa** 3D continuous-physics emergence benchmark.

> **Can your AI start from completely random weights (Point 0), with ZERO game rules, ZERO physics equations, and ZERO pre-training, and beat an equal-speed 3D Ping-Pong Expert in a single live stream on 1 GPU?**

![KEEP-TABULA Publication Benchmark Chart](results/keep_wmet_benchmark_chart.png)

---

## Live 3D WebGL Capture (Real-Time `1×` · Equal Speed `2.4 vs 2.4 m/s`)

![Real 3D WebGL Capture — KEEP-WMET All 4 Tiers Unlocked in 574 Points](results/keep_wmet_smooth_3d_contact.png)

---

## Why This Benchmark Is Hard

Most robotics and RL benchmarks rely on massive offline pre-training, thousands of parallel simulator workers, or hand-coded physics heuristics. **The KEEP-TABULA Challenge** enforces strict real-world emergence rules:

1. **True Tabula Rasa (Point 0)**: Agent starts with 100 % random weights — zero pre-training, zero demonstrations.
2. **100 % Agnostic Interface**: The agent receives only a raw 10-D state vector `obs` and scalar reward `r`, and outputs a 2-D continuous action `[move_cmd, aim_cmd] ∈ [-1, 1]²`. **Zero task-specific equations or opponent-prediction heuristics allowed.**
3. **Strict Equal Speed**: Agent and Expert have the **exact same maximum paddle speed (`2.4 m/s vs 2.4 m/s`)** and identical smash physics (`0.42–0.66 s` flight time).
4. **Zero Free Points**: `Timeout (> 450 steps) = DRAW (0 points to either side)`.
5. **Single-Stream Online Learning**: One live match stream — no 4,096 parallel PPO workers.

---

## Official Leaderboard (Equal Speed `2.4 vs 2.4 m/s` · `Timeout = DRAW`)

| Model / Method | Tier 1 (1st Return) | Tier 2 (Rallies ≥ 3) | Tier 3 (Expert ≥ 50% WR) | Tier 4 (Beat Expert ≥ 70% WR) | Peak Rolling 20-pt WR | World-Model Physics Error |
|---|---:|---:|---:|---:|---:|---:|
| **Pure `KEEP-WMET` (Full 6-Brick + System-2)** *(Ameforge, proprietary)* | **Point 3** (`15.7 s`) | **Point 96** (`5.0 min`) | **Point 225** (`28.5 min`) ★ | **Point 574** (`55.5 min`) ★ | **`80.0 %`** *(avg rally up to `5.2`)* | **`0.011`** *(10×+ drop)* |
| **Pure `KEEP-WMET` (System-1 reflex only)** *(Ablation)* | Point 32 (`66.9 s`) | Point 271 (`7.4 min`) | Point 3,298 (`77.8 min`) | Point 6,436 (`122.5 min`) | `75.0 %` *(avg rally `6.15`)* | `0.005` (`22.8×` drop) |
| **Standard PPO Baseline** (`baseline_ppo.py`) | Random | Stagnates | Never reached | Never reached | `< 15 %` *(avg rally `0.60`)* | N/A |

Verified live CUDA run snapshots:
- [`results/keep_wmet_v2_system2_verified_587pts.json`](results/keep_wmet_v2_system2_verified_587pts.json) (**NEW RECORD**: All 4 Tiers Unlocked in **574 points**, **80.0 %** peak WR, `11.2×–14.7×` faster via native System-2 Mental Rollout)
- [`results/keep_wmet_verified_13861pts.json`](results/keep_wmet_verified_13861pts.json) (Ablation without live System-2 rollout · 20,883 valid hits)
- [`results/keep_wmet_verified_4175pts.json`](results/keep_wmet_verified_4175pts.json) (Mid-run ablation snapshot)

---

## Quick Start — Test Your Own Model

```bash
pip install numpy torch

# 1. Run the standard PPO baseline under exact Tabula Rasa rules
python baseline_ppo.py --points 500

# 2. Evaluate your own agnostic agent
python evaluate_submission.py --agent random --points 200
```

### Environment Interface (`env_pingpong_3d.py`)

```python
from env_pingpong_3d import FairPingPong3DEnv

env = FairPingPong3DEnv(seed=2026)
obs = env.reset_point()  # np.ndarray shape (10,) float32
while True:
    action = your_agent.act(obs)  # np.ndarray shape (2,) in [-1, 1]
    next_obs, reward, done, winner, info = env.step(action)
    your_agent.observe(obs, action, reward, next_obs, done)
    obs = next_obs
    if done:
        obs = env.reset_point()
```

---

## About `KEEP-WMET` (`KWMET` / `KEEP-WME-TABULA`)

**`KEEP-WMET`** is Ameforge's proprietary agnostic emergence protocol built on **`KEEP-WME`** (*KEEP World-Model Energy*).

*IP Notice: This public repository contains ONLY the open 3D physics arena, standardized evaluation harness, verified run logs, and standard PPO baseline so any research lab can benchmark their own architectures under identical fair conditions. The proprietary Pure KEEP architecture remains closed-source.*

© 2026 **Ameforge** — [https://www.ameforge.tech](https://www.ameforge.tech) · Developer Portal: [https://api.ameforge.tech](https://api.ameforge.tech)
