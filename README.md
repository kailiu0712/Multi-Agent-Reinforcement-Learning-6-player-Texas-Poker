# 6-Player No-Limit Texas Hold'em — Multi-Agent PPO Self-Play

> **Play online:** [https://poker-play-rl-kai.lovable.app](https://poker-play-rl-kai.lovable.app)
>
> Sit down at a 6-player table against the trained PPO agent and five configurable
> heuristic-style opponents. The full game engine runs on a Hugging Face Space;
> the React frontend handles rendering and input.

---

## Table of Contents

1. [Overview](#overview)
2. [Environment & Action Space](#environment--action-space)
3. [Network Architecture](#network-architecture)
4. [Opponent Pool & Heuristic Agents](#opponent-pool--heuristic-agents)
5. [Showdown Profiling](#showdown-profiling)
6. [Hand Strength Estimation](#hand-strength-estimation)
7. [Training Pipeline](#training-pipeline)
8. [Hyperparameters](#hyperparameters)
9. [Reward Shaping](#reward-shaping)
10. [Results](#results)
11. [Deployment](#deployment)

---

## Overview

This system trains a poker agent for 6-player **no-limit Texas Hold'em** using
**Proximal Policy Optimization (PPO)** with multi-agent self-play.

Key design decisions:

| Aspect | Choice | Rationale |
|--------|--------|-----------|
| Algorithm | PPO with clipped surrogate | Stable on-policy learning; easy to tune |
| Observation augmentation | Showdown profile features | Agent can exploit opponent tendencies |
| Opponent curriculum | Heuristics → self-play | Avoids early degenerate self-play |
| Advantage estimation | GAE(λ=0.95) | Balances bias/variance over multi-action hands |
| Hand strength | Offline Monte Carlo chart | Fast, deterministic equity lookups at inference |
| Deployment | ONNX export | No PyTorch dependency on the HF Space |

---

## Environment & Action Space

**PettingZoo** `texas_holdem_no_limit_v6` with `num_players = 6`.

### Observation (84 dimensions)

```
[0 : 52]   Card one-hot encoding      52 bits, one per card (13 ranks × 4 suits)
[52]       Normalised pot size         pot / (num_players × stack)
[53]       Normalised call amount      call / stack
[54 : 84]  Showdown profile features  5 opponents × 6 features each (see §Showdown Profiling)
```

### Action Space (Discrete 5)

| Index | Action | Description |
|-------|--------|-------------|
| 0 | Fold | Surrender the hand |
| 1 | Check / Call | Match current bet or check if no bet |
| 2 | Raise ½ Pot | Raise to current bet + ½ pot |
| 3 | Raise Pot | Raise to current bet + full pot |
| 4 | All-In | Commit entire remaining stack |

Illegal actions are masked to −∞ before the softmax so the policy never selects them.

---

## Network Architecture

Both the **policy network** and the **value network** share the same MLP backbone
architecture; only the output head differs.

```
Input (84-dim)
    │
    ▼
Linear(84 → 128) → LayerNorm → ReLU
    │
    ▼
Linear(128 → 128) → LayerNorm → ReLU
    │
    ├──► Linear(128 → 5)   PolicyNet  (raw logits, masked + softmax → Categorical)
    └──► Linear(128 → 1)   ValueNet   (scalar state value V(s))
```

**LayerNorm** (instead of BatchNorm) is used throughout because episode mini-batches
are small and contain sequences of non-i.i.d. states.

The exported **ONNX model** (`outputs/best_hero.onnx`) fixes `obs_dim = 84` and
`action_dim = 5` so it can be loaded by `onnxruntime` on the HF Space with no
PyTorch dependency.

---

## Opponent Pool & Heuristic Agents

During training the hero agent faces a **mixed opponent pool** drawn from two sources:

### Heuristic Agents (always available)

Seven hand-crafted styles parameterised by opening thresholds, aggression weights,
and reaction to action history and opponent profiling:

| Style | VPIP (approx.) | Aggression | Character |
|-------|:--------------:|:----------:|-----------|
| `random` | 100% | random | Baseline; pure uniform over legal actions |
| `loose_passive` | ~53% | 26% | Plays many hands but rarely raises |
| `tight_passive` | ~60% | 18% | Tight range, folds to pressure; calls at showdown |
| `calling_station` | ~64% | 14% | Extremely wide call range; almost never folds |
| `nit_reg` | ~71% | 17% | Very tight opener; high fold-to-3-bet rate |
| `solid_reg` | ~61% | 31% | Balanced; adapts to action history and opponent profile |
| `aggressive` | ~50% | 68% | Frequent raises and bluffs; exploits passive opponents |

Each agent computes **per-action weights** from:
- Preflop hand strength (lookup in offline Monte Carlo chart)
- Position (early / middle / late relative to dealer)
- Pot pressure (stack-to-pot ratio)
- Action history within the hand (detects re-raise squeezes)
- Opponent showdown profile (adjusts vs. known bluffers / calling stations)

### Past Hero Checkpoints

Every `snapshot_every` iterations the current hero policy is frozen and added to
the opponent pool. Snapshots are **weighted by eval score** so more capable past
versions are sampled more often. The pool is capped at `max_snapshots = 8`
(oldest / weakest pruned first).

### Opponent Mix per Stage

```
Stage 1:  100% heuristic agents  (no self-play — hero too weak to provide signal)
Stage 2:   60% heuristic  |  30% latest hero  |  10% past checkpoints
Stage 3:   40% heuristic  |  40% latest hero  |  20% past checkpoints
```

This curriculum prevents **degenerate self-play** early in training (both agents
collapsing to "fold or shove") while gradually increasing self-play pressure as
the hero becomes competent.

---

## Showdown Profiling

At every showdown the system records each opponent's revealed hand strength and
compares it against their in-hand betting history. These statistics are maintained
per opponent via **exponential moving average** (α = 0.18, ≈ 6-episode half-life)
and appended to the hero's observation so the policy can adapt online.

### Features tracked (6 per opponent)

| Feature | Meaning |
|---------|---------|
| `weak_large_bet_showdown_rate` | P(final strength < 0.45 \| large bet placed) — bluff detection |
| `strong_large_bet_showdown_rate` | P(final strength > 0.75 \| large bet placed) — value bet detection |
| `preflop_looseness` | P(weak preflop hand played) — range width estimate |
| `call_down_stickiness` | P(called down with marginal+ strength) |
| `aggression_frequency` | aggressive actions / total actions |
| `confidence` | Number of observed showdowns (scales all features toward 0 when low) |

With 5 opponents, these 6 features × 5 = **30 showdown dimensions** are appended
to the 54-dim base observation for a total input size of **84**.

The heuristic agents also read the same profile store at action time, allowing
them to tighten vs. known bluffers and loosen vs. passive opponents.

---

## Hand Strength Estimation

An **offline Monte Carlo chart** (`outputs/strength_chart.json`) is built by
`generate_strength_chart.py` before training begins.

### Preflop chart

All 1 326 two-card combos are mapped to canonical buckets (e.g. `AA`, `AKs`, `AKo`,
`72o`). For each bucket and each player count (2–8), equity is estimated over
`96` Monte Carlo rollouts, resulting in a fast O(1) lookup at training time.

```python
canonical_preflop_key("AS", "KS")  →  "AKs"
estimate_preflop_strength("AKs", num_players=6)  →  0.657
```

### Postflop chart

Random (hand, board) draws are binned by a feature snapshot:

```
{stage}|c{texture_category}|b{made_hand_bin}|fd{flush_draw}|sd{straight_draw}|hu{hole_usage}|bp{board_paired}
```

A fallback hierarchy from most specific to least specific key is tried until a
bucket with ≥ 12 samples is found:

```
1. Full key (texture + draws + hole usage + board paired)
2. Key without hole usage / board paired
3. Key with only texture + draws
4. Key with only texture + made-hand bin
5. Key with only texture category
```

**Strength buckets** used downstream in reward shaping and runner metrics:

| Bucket | Equity range |
|--------|:------------:|
| `weak` | [0.00, 0.40) |
| `marginal` | [0.40, 0.58) |
| `strong` | [0.58, 0.78) |
| `premium` | [0.78, 1.00] |

---

## Training Pipeline

### Stage overview

Three stages are defined in `config.yaml` and run sequentially for **26 total iterations**:

```
┌──────────────────────────────────────────────────────────────────────┐
│  heuristic_bootstrap  (8 iters × 48 eps/iter)                        │
│  Hero:     random init  →  learns basic poker against 7 styles       │
│  Opponent: 100% heuristic (no self-play)                             │
│  Snapshots / eval every 2 iters                                      │
└──────────────────────────────────────────────────────────────────────┘
              │  best_checkpoint  (highest smoothed eval BB/100)
              ▼
┌──────────────────────────────────────────────────────────────────────┐
│  mixed_league  (6 iters × 48 eps/iter)                               │
│  Hero:     continues from heuristic_bootstrap best                   │
│  Opponent: 90% heuristic | 5% latest hero | 5% checkpoints          │
│  Snapshots / eval every 2 iters                                      │
└──────────────────────────────────────────────────────────────────────┘
              │  best_checkpoint
              ▼
┌──────────────────────────────────────────────────────────────────────┐
│  mixed_league_full  (12 iters × 48 eps/iter)                         │
│  Hero:     continues from mixed_league best                          │
│  Opponent: 72% heuristic | 10% latest hero | 10% checkpoints        │
│  Snapshots / eval every 2 iters                                      │
└──────────────────────────────────────────────────────────────────────┘
              │
              ▼
        best_hero.pt  →  export_onnx.py  →  best_hero.onnx  →  HF Space
```

### Per-iteration loop

```
for iteration in 1 … N:
    batch  = runner.collect_batch(episodes, opponent_mix, min_transitions)
    agent.update(batch)           # PPO update (value epochs then policy epochs)

    if iteration % snapshot_every == 0:
        pool.add_snapshot(hero)   # freeze current policy into opponent pool

    if iteration % eval_every == 0:
        score = runner.evaluate(eval_episodes, eval_mix)
        if score > best_score:
            hero.save("best_hero.pt")   # track global best checkpoint
```

### PPO update (per mini-batch)

```
1. Compute GAE(λ) advantages:  A_t = Σ_{k≥0} (γλ)^k δ_{t+k},  δ = r + γV(s') − V(s)
2. Normalise advantages:        A_t ← (A_t − mean(A)) / (std(A) + ε)
3. Value epochs (×4):
       L_V = HuberLoss(V_θ(s), R_t)     R_t = A_t + V(s)  (TD targets)
4. Policy epochs (×4):
       r_t(θ) = π_θ(a|s) / π_{θ_old}(a|s)
       L_π = −E[min(r_t A_t, clip(r_t, 1±ε) A_t)] − β · H[π_θ]
5. Gradient clipping: max-norm 0.5
```

---

## Hyperparameters

| Parameter | `heuristic_bootstrap` | `mixed_league` | `mixed_league_full` |
|-----------|:---------------------:|:--------------:|:-------------------:|
| Iterations | 8 | 6 | 12 |
| Episodes / batch | 48 | 48 | 48 |
| Min hero transitions / batch | 256 | 256 | 256 |
| Mini-batch size | 128 | 128 | 128 |
| Learning rate | 3×10⁻⁴ | 3×10⁻⁴ | 3×10⁻⁴ |
| Entropy coef β | 0.01 | 0.01 | 0.01 |
| PPO clip ε | 0.2 | 0.2 | 0.2 |
| GAE λ | 0.95 | 0.95 | 0.95 |
| Policy / Value epochs | 4 / 4 | 4 / 4 | 4 / 4 |
| Value loss | Huber | Huber | Huber |
| Reward scale | 100 | 100 | 100 |
| Snapshot / eval every | 2 | 2 | 2 |
| Max snapshots in pool | 16 | 16 | 16 |
| Self-play (latest + ckpt) | 0% | 10% | 20% |

---

## Reward Shaping

To bootstrap sound preflop fundamentals, small shaping bonuses and penalties are
applied during batch collection based on hand strength, position, and opponent
profile. These are annealed or removed in later training.

| Situation | Adjustment | Condition |
|-----------|:----------:|-----------|
| Weak open (strength < 0.46) | up to −0.16 BB | limps/raises with sub-threshold hand |
| Weak call vs. bet (strength < 0.36) | up to −0.10 BB | hero calls facing a bet |
| Dominated 3-bet defence (strength < 0.46) | up to −0.14 BB | re-raised preflop |
| Weak 4-bet continue (strength < 0.60) | up to −0.20 BB | facing 4-bet with marginal hand |
| Value aggression (strength > 0.70) | up to +0.05 BB | raises with strong holding |
| Value 4-bet (strength > 0.84) | up to +0.08 BB | 4-bets with premium hand |

Adjustments are scaled by pot pressure and opponent aggression profile so they
are smaller in high-pressure spots where folding is already mathematically correct.

---

## Results

Training ran on CPU. Stage 1 converged reliably; Stages 2–3 exhibited the
expected self-play oscillation, but the best-checkpoint selection captured the
performance peak before cycling degraded it.

### Multi-Agent Training Metrics

The plots below are produced by `main.py` during training. **Mean Return** and
**BB/100** track per-iteration episode performance. **VPIP** (Voluntarily Put
money In Pot) and **PFR** (Pre-Flop Raise) are standard poker statistics that
measure how often the agent plays and raises preflop — healthy values for a
6-player game are VPIP ≈ 20–35%, PFR ≈ 15–25%.

![Training metrics — Mean Return, BB/100, VPIP, PFR across training iterations](outputs/training_metrics.png)

High variance in return and BB/100 is expected: no-limit chip swings are large
relative to starting stacks. VPIP and PFR trend upward and stabilise in the
0.6–0.8 range, indicating the agent learns to enter more pots aggressively as
it gains confidence in its hand-strength estimates.

### Evaluation Suites

Five fixed evaluation pools (each containing a different mix of heuristic styles)
are run periodically so that performance can be tracked against held-out opponents
independently of the training pool.

| Suite | Composition |
|-------|-------------|
| `aggressive_calling_station_pool` | Heavy mix of aggressive + calling-station opponents |
| `anti_bluff_reg_pool` | Solid-reg opponents calibrated to punish bluffing |
| `balanced_reg_pool` | Even distribution of all 7 heuristic styles |
| `checkpoint_pool` | Past frozen hero snapshots from earlier in training |
| `foldy_pool` | Tight-passive + nit opponents that fold to pressure |

![Evaluation Mean Return, BB/100, and Win Rate across five fixed opponent pools](outputs/evaluation_metrics.png)

Key observations:
- **Win rate** jumps from ~30–40% to **80–90%** around iteration 14–15 for most
  pools, marking the point where the hero consistently outplays heuristic opponents.
- The **checkpoint pool** (red) is the hardest: the agent never reaches the
  same win rate against past versions of itself, reflecting the inherent
  difficulty of self-play.
- **BB/100** spikes strongly in the checkpoint pool around iter 14–15 then
  settles, consistent with a period of rapid exploitation before the pool adapts.

---

### Final Evaluation Results (iteration 26 — `mixed_league_full`)

Best checkpoint found at **iteration 20** with eval score **204.5 BB/100**
(smoothed over selection suites: `balanced_reg_pool`, `anti_bluff_reg_pool`,
`aggressive_calling_station_pool`, `checkpoint_pool`).

| Eval Suite | Win Rate | BB / 100 | Mean Return |
|------------|:--------:|:--------:|:-----------:|
| `foldy_pool` | **77.7%** | +182.1 | +3.64 |
| `balanced_reg_pool` | **81.9%** | +119.5 | +2.39 |
| `anti_bluff_reg_pool` | **86.3%** | +36.4 | +0.73 |
| `aggressive_calling_station_pool` | **81.3%** | +147.9 | +2.96 |
| `checkpoint_pool` | 33.6% | +535.0 | +10.70 |

The `checkpoint_pool` win rate (33.6%) looks low but the mean return (+10.70)
is highest — the agent wins large pots when it does win against past versions
of itself, which tend to overbluff and build big pots. The `anti_bluff_reg_pool`
is the tightest positive result because those opponents are specifically tuned to
call down bluffs.

### Final Training Metrics (iteration 26)

| Metric | Value |
|--------|-------|
| Total iterations | 26 (8 + 6 + 12) |
| Best eval score | **204.5 BB/100** (iter 20) |
| Final win rate (training) | 52.8% |
| Final VPIP | 68.3% |
| Final PFR | 53.2% |
| Final fold rate | 30.5% |
| Final aggression rate | 48.8% |
| Avg hand length | 2.03 decisions |
| Reward scale | ÷ 100 (normalised chip units) |

### Action Distribution at Final Iteration

```
  Fold   Check/Call   Raise½   RaisePot   All-In
  30.5%    ~21.5%      n/a      ~27.0%    ~21.0%    (training mix)
```

High VPIP (68%) and PFR (53%) confirm the agent plays aggressively preflop.
Fold rate of 30.5% reflects disciplined folding when facing 3-bets or
unfavourable board textures — a significant improvement over the random-baseline
style learned in `heuristic_bootstrap`.

---

## Deployment

### Hugging Face Space

The Space runs a **FastAPI** service mounting the original **Gradio** UI under `/gradio`:

| Endpoint | Purpose |
|----------|---------|
| `GET /` | Health check `{"ok": true, "service": "texas-holdem-session"}` |
| `POST /api/session/new` | Create game session, deal first hand |
| `POST /api/session/{id}/action` | Human action 0–4 |
| `POST /api/session/{id}/new_hand` | Start next hand, keep chip totals |
| `GET /api/session/{id}/state` | Current game state (polling) |
| `GET /gradio` | Original Gradio interface |
| `GET /docs` | Auto-generated OpenAPI docs |

The agent is loaded as an **ONNX model** (`outputs/best_hero.onnx`) via
`onnxruntime`, with a `.pt` checkpoint fallback, then heuristic random as a
last resort. Session state is stored in-memory with a 1-hour TTL.

### Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# (One-time) generate hand strength chart — takes ~10 min
python multi-agent/generate_strength_chart.py

# Train all three stages
python multi-agent/main.py

# Export to ONNX after training
python multi-agent/export_onnx.py

# Launch full FastAPI + Gradio service locally
uvicorn app:app --host 127.0.0.1 --port 7860
# Gradio UI  →  http://127.0.0.1:7860/gradio
# Session API →  http://127.0.0.1:7860/api/session/new
```

### File Map

```
multi-agent/
├── main.py                    Training orchestrator (staged loop, eval, checkpointing)
├── agents/
│   ├── base_agent.py          Actor-critic base (get_action, save/load)
│   └── ppo_agent.py           PPO update (GAE, clipped surrogate, entropy)
├── environments/
│   ├── texas_holdem_env.py    PettingZoo env wrapper + spec detection
│   └── runner.py              Episode collection, evaluation, reward shaping
├── networks/
│   └── policy_value_network.py  MLP backbone (PolicyNet + ValueNet, LayerNorm)
├── opponents/
│   ├── heuristic_agent.py     7 parameterised rule-based opponents
│   └── checkpoint_agent.py    Frozen past-hero checkpoint agent
├── population.py              Opponent pool: heuristics + scored snapshots
├── showdown_profile.py        EMA per-opponent behavioural tracking (6 features × 5 opps)
├── hand_evaluator.py          Hand scoring + Monte Carlo strength chart lookup
├── generate_strength_chart.py Offline preflop/postflop equity chart builder
├── evaluation.py              Eval history summarisation
├── export_onnx.py             Export best_hero.pt → best_hero.onnx
├── poker_ui.py                Gradio 6-player interactive UI + Gradio predict endpoint
├── session_api.py             FastAPI REST session endpoints
└── utils.py                   CSV / JSON / PNG metrics output
```
