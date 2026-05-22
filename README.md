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

```
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 1 — Heuristic Warm-up (20 iters × 64 eps/iter)               │
│  Hero:     random init  →  learns basic poker against 7 styles       │
│  Opponent: 100% heuristic                                            │
└──────────────────────────────────────────────────────────────────────┘
              │  best_checkpoint  (highest smoothed eval reward)
              ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 2 — Self-Play Transition (80 iters × 256 eps/iter)            │
│  Hero:     loaded from Stage 1 best                                  │
│  Opponent: 60% heuristic | 30% latest | 10% checkpoints             │
│  Opponent sync: every 25 iters  (slow → reduces cycling)            │
│  Entropy coef: 0.03  (resists fold/shove collapse)                  │
└──────────────────────────────────────────────────────────────────────┘
              │  best_checkpoint
              ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Stage 3 — Deep Self-Play (60 iters × 256 eps/iter)                  │
│  Hero:     loaded from Stage 2 best                                  │
│  Opponent: 40% heuristic | 40% latest | 20% checkpoints             │
│  Opponent sync: every 20 iters                                        │
│  Entropy coef: 0.02                                                  │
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
3. Value epochs (×5):
       L_V = HuberLoss(V_θ(s), R_t)     R_t = A_t + V(s)  (TD targets)
4. Policy epochs (×5):
       r_t(θ) = π_θ(a|s) / π_{θ_old}(a|s)
       L_π = −E[min(r_t A_t, clip(r_t, 1±ε) A_t)] − β · H[π_θ]
5. Gradient clipping: max-norm 0.5
```

---

## Hyperparameters

| Parameter | Stage 1 | Stage 2 | Stage 3 |
|-----------|:-------:|:-------:|:-------:|
| Iterations | 20 | 80 | 60 |
| Episodes / batch | 64 | 256 | 256 |
| Mini-batch size | 64 | 128 | 128 |
| Learning rate | 3×10⁻⁴ | 5×10⁻⁵ | 3×10⁻⁵ |
| Entropy coef β | 0.01 | **0.03** | **0.02** |
| PPO clip ε | 0.2 | 0.2 | 0.2 |
| GAE λ | 0.95 | 0.95 | 0.95 |
| Policy epochs | 5 | 5 | 5 |
| Value epochs | 5 | 5 | 5 |
| Opponent sync freq | — | every 25 | every 20 |
| Max snapshots in pool | — | 8 | 8 |

**Why higher entropy in Stage 2?** When self-play starts, the agent faces a copy
of itself and quickly collapses to a degenerate "fold or shove" policy. The higher
entropy coefficient (0.03 vs 0.01) keeps the distribution spread, enabling
exploration of mixed strategies before they collapse.

**Why best-checkpoint loading between stages?** PPO policies often *regress* near
the end of a stage due to self-play cycling (learner and opponent chase each other).
Loading the *best* (highest smoothed reward) checkpoint rather than the *final*
one prevents carrying a degraded policy into the next stage.

---

## Reward Shaping

To bootstrap sound preflop fundamentals, small shaping bonuses and penalties are
applied during batch collection based on hand strength, position, and opponent
profile. These are annealed or removed in later training.

| Situation | Adjustment | Condition |
|-----------|:----------:|-----------|
| Weak open (strength < 0.42) | up to −0.15 BB | limps/raises with sub-threshold hand |
| Weak call vs. bet (strength < 0.32) | up to −0.06 BB | hero calls facing a bet |
| Dominated 3-bet defence (strength < 0.38) | up to −0.12 BB | re-raised preflop |
| Weak 4-bet continue (strength < 0.45) | up to −0.24 BB | facing 4-bet with marginal hand |
| Value aggression (strength > 0.72) | up to +0.05 BB | raises with premium holding |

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

### Stage 1 — vs. Random Opponents

| Agent | Final Reward | Best Reward | Win Rate |
|-------|:-----------:|:-----------:|:--------:|
| stage1_agent_1 | +3.58 chips | **+13.41** (iter 15) | 72.7% |
| stage1_agent_2 | +15.84 chips | **+16.44** (iter 11) | 82.0% |

Both agents quickly exceeded 70% win rate against random opponents and developed
a raise-heavy preflop strategy (raise_full ~51%, all-in ~22%), indicating
successful exploitation of uniform random action selection.

![Stage 1 reward, win rate, and action distribution for both agents](../results/stage1_reward_winrate.png)

Both agents' win rates trend clearly upward (agent_2 reaching ~82%). The action
distribution panel shows both converging toward a mix of check/call and raise_full,
with all-in appearing frequently against the random baseline.

### Stage 2 — Self-Play Transition (80 iterations)

| Metric | Value |
|--------|-------|
| Best avg reward | **+13.35** chips (iter 45) |
| Final avg reward | +10.60 chips |
| Final win rate | 45.3% |
| Final fold rate | 9.2% |
| Final check/call rate | 38.5% |
| Final raise-pot rate | 30.5% |
| Final all-in rate | 19.1% |
| Avg hand length | 2.42 decisions |

Win rate converges near 50% (expected in symmetric self-play). The policy develops
more diverse post-flop play: hand length grew from ~2.0 (preflop all-in) toward
~3.4 decisions in the middle of training, indicating the agent started seeing flop
and turn boards. Degradation after iter 45 reflects self-play cycling.

![Stage 2 reward, win rate, and action distribution (80 iterations)](../results/stage2_reward_winrate.png)

The reward curve shows high variance throughout (±7.5 chips per iteration),
characteristic of no-limit self-play. The win rate oscillates tightly around
50%, confirming a roughly symmetric match. In the action distribution panel,
check/call_rate (green) dominates while fold_rate (orange) and raise_half_rate
(blue) gradually creep up in the second half — a sign of the policy learning to
be more selective.

### Stage 3 — Deep Self-Play (60 iterations)

| Metric | Value |
|--------|-------|
| Best avg reward | **+18.40** chips (iter 15) |
| Final avg reward | +6.71 chips |
| Final win rate | 39.8% |
| Final fold rate | 15.7% |
| Final check/call rate | 30.2% |
| Final raise-pot rate | 31.0% |
| Final all-in rate | 22.1% |
| Avg hand length | 1.94 decisions |

Stage 3 starts from the Stage 2 best checkpoint and uses a more aggressive
opponent mix (40% self-play). The best reward (+18.40 at iter 15) exceeds the
Stage 2 peak, confirming the value of best-checkpoint carryover. The regression
thereafter is a known self-play artefact: the frozen opponent adapts faster than
the learner can re-optimise, causing cycling.

![Stage 3 reward, win rate, and action distribution (60 iterations)](../results/stage3_reward_winrate.png)

Compared to Stage 2, the win rate is slightly lower (~40–45%) but more stable.
The action distribution shows a continued shift: fold_rate rises further while
check/call_rate falls, consistent with the agent learning that the self-play
opponent punishes passive calling.

### Action Distribution Evolution

```
             Fold    Call    Raise½  RaisePot  All-In
Stage 1:     3.2%   19.2%    4.8%    51.2%    21.6%  ← aggressive vs. randoms
Stage 2:     9.2%   38.5%    2.8%    30.5%    19.1%  ← more balanced post-flop
Stage 3:    15.7%   30.2%    1.0%    31.0%    22.1%  ← higher fold + all-in (bimodal)
```

The progression shows the agent learning to **fold more** (from 3% → 16%) and
**differentiate bet sizes** as opponent quality increases with self-play pressure.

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
