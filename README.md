# The KEEP-TABULA Challenge (`KEEP-WMET` Benchmark)

**Ameforge Research** — An open, strictly fair, **Tabula Rasa** 3D continuous-physics emergence benchmark.

> **Can an AI learn 3D ping-pong live from 100 % random weights — with zero game rules, zero physics equations, zero pre-training, and strict equal paddle speed (`2.4 vs 2.4 m/s`)?**

![KEEP-TABULA Honest Benchmark Chart](results/keep_wmet_benchmark_chart.png)

---

## Live 3D WebGL Capture (Real-Time `1×` · Equal Speed `2.4 vs 2.4 m/s`)

![Real 3D WebGL Capture — KEEP-WMET Live Rallies](results/keep_wmet_smooth_3d_contact.png)

---

## Benchmark Rules (Strict Fairness)

1. **True Tabula Rasa (Point 0)**: Agent starts with 100 % random weights — zero pre-training, zero demonstrations.
2. **100 % Agnostic Interface**: Raw 10-D state vector `obs` + scalar reward `r` → 2-D continuous action `[move_cmd, aim_cmd] ∈ [-1, 1]²`. **Zero task-specific equations or opponent heuristics.**
3. **Strict Equal Speed**: Agent and Expert move at the **exact same max speed (`2.4 m/s vs 2.4 m/s`)** with identical smash physics (`0.42–0.66 s` flight time).
4. **Zero Free Points**: `Timeout (> 450 steps) = DRAW (0 points to either side)`.
5. **Single-Stream Online Learning**: One live match stream on 1 GPU.

---

## Honest Results & Comparison (Equal Speed `2.4 vs 2.4 m/s` · `Timeout = DRAW`)

| Model / Method | Runs | Tier 2 (Rallies ≥ 3 hits) | Tier 3 (50% WR / 20 pts) | Tier 4 (70% WR / 20 pts) | Notes |
|---|---:|---:|---:|---:|---|
| **Pure `KEEP-WMET` (Full 6-Brick + System-2)** *(Ameforge, proprietary)* | 1 | **Point 96** (`5.0 min`) ★ | **Point 225** (`28.5 min`) | Point 574 (`55.5 min`) · peak `80%` | **2.6×–4.9× faster early emergence**; full-match score `199–387` |
| **Standard PPO (Stable-Baselines3 defaults)** | 10 | `252–474` pts | — | **`340–478` pts** *(9/10 runs)* ★ | **Faster late-stage stabilization to 70% WR** |
| **Pure `KEEP-WMET` (No live System-2 ablation)** | 1 | Point 271 | Point 3,298 | Point 6,436 · peak `75%` | Isolates **`11.2×–14.7×`** gain from native mental rollout |
| **Minimal PyTorch PPO starter (`baseline_ppo.py`, no GAE/SB3)** | 1 | Not reached @ 300 pts | Not reached @ 300 pts | Not reached @ 300 pts | Lightweight zero-dependency starter (`10–290` @ 300 pts); use SB3 PPO for a strong RL baseline |

### Key Takeaways & Honest Limitations
- **Where `KEEP-WMET` wins**: Fast early physical emergence (**3+ hit rallies at Point 96** vs **252–474** for Stable-Baselines3 PPO) without Attention, Conv2d, or PPO, and a **`11.2×–14.7×`** speedup from letting the model imagine candidate futures before acting (`574` vs `6,436` points).
- **Where Standard PPO (SB3) currently wins**: Late-stage stabilization — SB3 PPO reaches 70 % rolling WR sooner (`340–478` points in 9/10 runs vs `574` for KEEP-WMET). Improving late-stage stability is our active next focus.
- **Full-match cumulative score**: `80 %` is a 20-point rolling peak; over the full 587-point run from Tabula Rasa, the scripted Expert leads `387–199`.
- **Reproducibility limit**: `KEEP-WMET` numbers come from a single run each and its proprietary architecture is not open-sourced; the 3D arena and evaluation harness are open so anyone can benchmark their own models under identical rules.
- **Known arena physics exploit**: Hitting the ball off-centre is a known exploit of this arena version; a hand-written rule can use it.

Verified JSON logs:
- [`results/keep_wmet_v2_system2_verified_587pts.json`](results/keep_wmet_v2_system2_verified_587pts.json)
- [`results/keep_wmet_verified_13861pts.json`](results/keep_wmet_verified_13861pts.json)
- [`results/keep_wmet_verified_4175pts.json`](results/keep_wmet_verified_4175pts.json)

---

## Quick Start — Play Head-to-Head Against Live-Learning `KEEP-WMET`

Every session opens a single persistent WebSocket (`wss://api.ameforge.tech/v1/arena/tabula/ws`, no API key required) where a **brand-new `KEEP-WMET` starts from 100 % random weights (Point 0) and learns live during your match**. Because KEEP starts completely untrained, **expect it to lose most early points** — a 300-point match (~20 minutes) lets you watch its rolling 50-point win rate climb live. Your own local model may also learn live during the match. Both sides get identical speed (`2.4 m/s`), mirrored observations, and alternating serves.

```bash
pip install numpy websockets

# Play a 300-point live match (~20 min) against a Tabula Rasa KEEP-WMET on Ameforge's server
python arena_vs_keep.py --agent expert --points 300
python arena_vs_keep.py --agent follower --points 300
```

### Connect Any Custom Model (PPO, SAC, Dreamer, Transformer, LLM, etc.)

Implement a class with `act(obs)` and `observe(obs, action, reward, next_obs, done)` and pass it directly to `run_live_match`:

```python
import asyncio, numpy as np
from arena_vs_keep import run_live_match

class MyModel:
    def act(self, obs: np.ndarray) -> np.ndarray:
        # obs: 10-D mirrored state; return [move_cmd, aim_cmd] in [-1, 1]^2
        return your_policy.predict(obs)

    def observe(self, obs, action, reward, next_obs, done):
        # Optional: update your own model live during the match
        your_policy.learn_step(obs, action, reward, next_obs, done)

asyncio.run(run_live_match(MyModel(), points=300))
```

Or connect directly from any language via raw WebSocket (`wss://api.ameforge.tech/v1/arena/tabula/ws`):
- **Send JSON**: `{"obs": [10 floats], "reward": 0.0, "done": false}`
- **Receive JSON**: `{"action": [move_cmd, aim_cmd]}`

*Note: To keep the live server responsive, concurrent sessions are capped (10 global / 1 per IP), inactive sessions close after 90 s, and sessions are capped at 1,000 points.*

### Or Benchmark Offline Against the Scripted Expert

```bash
pip install numpy torch
python evaluate_submission.py --agent random --points 200
```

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

© 2026 **Ameforge** — [https://www.ameforge.tech](https://www.ameforge.tech) · Developer Portal: [https://api.ameforge.tech](https://api.ameforge.tech)
