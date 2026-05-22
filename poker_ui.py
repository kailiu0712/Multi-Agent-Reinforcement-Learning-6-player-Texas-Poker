"""6-player no-limit Texas Hold'em — interactive Gradio UI.

Uses the multi-agent training system:
  - Human plays as player_0.
  - Opponents 1-5 are chosen from heuristic styles or a trained checkpoint.
  - PettingZoo texas_holdem_no_limit_v6 drives the game engine.

Run from the multi-agent/ directory:
    python poker_ui.py
or via Gradio's share link for remote access.
"""

import sys
import os
from pathlib import Path

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

import gradio as gr
import numpy as np
import torch

from environments.texas_holdem_env import make_env, detect_env_specs
from opponents.heuristic_agent import HeuristicAgent
from opponents.checkpoint_agent import CheckpointPolicyAgent
from showdown_profile import ShowdownProfileStore, PROFILE_FEATURE_KEYS


# ── Constants ──────────────────────────────────────────────────────────────────

NUM_PLAYERS    = 6
STARTING_CHIPS = 100      # matches rlcard's init_chips (100/player); one all-in = full stack

ACTION_NAMES = {
    0: "Fold",
    1: "Check / Call",
    2: "Raise ½ Pot",
    3: "Raise Full Pot",
    4: "All-In",
}
ACTION_EMOJI = {0: "🚫", 1: "✅", 2: "📈", 3: "💰", 4: "🔥"}

HEURISTIC_STYLES = [
    "random", "loose_passive", "tight_passive",
    "calling_station", "nit_reg", "solid_reg", "aggressive",
]
STYLE_LABEL = {s: s.replace("_", " ").title() for s in HEURISTIC_STYLES}
STYLE_LABEL["latest"] = "Latest Trained Agent"
ALL_STYLES = ["latest"] + HEURISTIC_STYLES

STREET_EMOJI = {"preflop": "🃏", "flop": "🌊", "turn": "🔄", "river": "🎯"}

# Trained checkpoint dimensions (from outputs/config_snapshot.yaml + training_summary.json)
_ONNX_OBS_DIM    = 84   # base_obs(54) + showdown_profile_features(5 opps * 6 features)
_ONNX_ACTION_DIM = 5
_ONNX_PATH       = _DIR / "outputs" / "best_hero.onnx"

_CARD_DIR = _DIR.parent / "poker_cards"
_RANKS    = list("A23456789TJQK")   # rlcard rank_map: A=0, 2=1, …, K=12
_SUITS    = list("SHDC")


# ── Card image helpers ─────────────────────────────────────────────────────────

def _to_display(card: str) -> str:
    """Convert internal suit+rank ('SA') → display rank+suit ('AS') for image filenames."""
    c = str(card).strip().upper()
    if len(c) == 2 and c[0] in "SHDC" and c[1] in "23456789TJQKA":
        return f"{c[1]}{c[0]}"
    return c  # already rank+suit or unrecognized

def _img(code: str):
    p = _CARD_DIR / f"{code}.png"
    return str(p) if p.exists() else None

def _back():
    return _img("BACK")

def _gallery(codes: list[str], revealed: bool = True, pad_to: int = 0) -> list:
    """Build [(path, caption)] list for gr.Gallery."""
    items = []
    for code in (codes or []):
        path = _img(code) if revealed else _back()
        if path:
            items.append((path, code if revealed else ""))
    while len(items) < pad_to:
        b = _back()
        if b:
            items.append((b, ""))
        else:
            break
    return items

def _decode_obs_cards(obs: np.ndarray) -> list[str]:
    """Decode the 52-bit card prefix of a PettingZoo observation into card codes."""
    bits = np.asarray(obs[:52], dtype=int)
    cards = []
    for si, suit in enumerate(_SUITS):
        for ri, rank in enumerate(_RANKS):
            if bits[13 * si + ri]:
                cards.append(f"{rank}{suit}")
    return cards


# ── ONNX policy agent ─────────────────────────────────────────────────────────

class OnnxPolicyAgent:
    """Loads best_hero.onnx and runs inference with onnxruntime — no PyTorch needed.

    Input:  obs float32 (batch=1, 84) = base_obs(54) + showdown_profile_features(30)
    Output: logits float32 (batch=1, 5); argmax over legal actions gives the action.
    """

    def __init__(self, onnx_path: str):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts)
        self.input_name = self.session.get_inputs()[0].name

    def get_action(self, obs: np.ndarray, mask: np.ndarray, **kwargs):
        """Return (action_id_int, dummy_log_prob=0) matching the HeuristicAgent interface."""
        x = obs.astype(np.float32).reshape(1, -1)
        logits = self.session.run(None, {self.input_name: x})[0][0]  # shape (5,)
        legal = np.where(np.asarray(mask, dtype=int) == 1)[0]
        if legal.size == 0:
            return 1, 0.0
        # Mask illegal actions to -inf, then argmax
        masked = np.full(len(logits), -1e9, dtype=np.float32)
        masked[legal] = logits[legal]
        action = int(np.argmax(masked))
        return action, 0.0


def _load_onnx_agent() -> OnnxPolicyAgent | None:
    """Load the ONNX agent once; return None if onnxruntime or the file is unavailable."""
    if not _ONNX_PATH.exists():
        return None
    try:
        return OnnxPolicyAgent(_ONNX_PATH)
    except Exception as exc:
        print(f"[WARN] OnnxPolicyAgent failed ({exc}).")
        return None


def _load_pt_agent() -> CheckpointPolicyAgent | None:
    """Fall back to the .pt checkpoint with the correct 84-dim obs when ONNX is absent."""
    pt_path = _DIR / "outputs" / "best_hero.pt"
    if not pt_path.exists():
        return None
    try:
        return CheckpointPolicyAgent(
            checkpoint_path=str(pt_path),
            obs_dim=_ONNX_OBS_DIM,       # 84: matches training obs space exactly
            action_dim=_ONNX_ACTION_DIM,
            network_kwargs={"hidden_layers": [128, 128], "use_layer_norm": True},
            device="cpu",
        )
    except Exception as exc:
        print(f"[WARN] .pt checkpoint load failed ({exc}).")
        return None


_ONNX_AGENT: OnnxPolicyAgent | None = None   # module-level singletons, loaded on first use
_PT_AGENT:   CheckpointPolicyAgent | None = None


# ── External predict API helper ───────────────────────────────────────────────

def _predict_fn(obs_json: str, mask_json: str) -> float:
    """Named Gradio API endpoint for external frontends.

    Accepts:
      obs_json  – JSON-encoded list[float], length 54 (base PettingZoo obs) or 84 (full).
                  If 54, zero-pads to 84 so the ONNX model receives the correct input.
      mask_json – JSON-encoded list[int], length 5 (1 = legal action, 0 = illegal).
    Returns:
      action as a float (0–4), cast from int for Gradio's gr.Number output.
    """
    import json
    obs  = np.array(json.loads(obs_json),  dtype=np.float32)
    mask = np.array(json.loads(mask_json), dtype=int)
    if obs.shape[0] < _ONNX_OBS_DIM:
        obs = np.concatenate([obs, np.zeros(_ONNX_OBS_DIM - obs.shape[0], dtype=np.float32)])
    global _ONNX_AGENT, _PT_AGENT
    if _ONNX_AGENT is None:
        _ONNX_AGENT = _load_onnx_agent()
    agent = _ONNX_AGENT
    if agent is None:
        if _PT_AGENT is None:
            _PT_AGENT = _load_pt_agent()
        agent = _PT_AGENT
    if agent is None:
        legal = np.flatnonzero(mask)
        return float(int(np.random.choice(legal)) if len(legal) else 1)
    action, _ = agent.get_action(obs=obs, mask=mask)
    return float(action)


# ── GameSession ────────────────────────────────────────────────────────────────

class GameSession:
    """All mutable game state for one match (multiple hands).

    Human is always player_0. Opponents player_1–player_5 are built from
    opp_styles (list of 5 style strings). Chip balances accumulate across hands.
    """

    # ── construction ──────────────────────────────────────────────────────────

    def __init__(
        self,
        opp_styles: list[str],
        model_path: str | None = None,
        starting_chips: int = STARTING_CHIPS,
    ):
        assert len(opp_styles) == NUM_PLAYERS - 1, "Need exactly 5 opponent styles."
        self.opp_styles = list(opp_styles)
        self.model_path = model_path
        self.agent_names = [f"player_{i}" for i in range(NUM_PLAYERS)]
        self.human = "player_0"

        self.agents: dict[str, object] = self._build_agents(opp_styles, model_path)

        self.showdown_store = ShowdownProfileStore(
            agent_names=self.agent_names, ema_alpha=0.18, confidence_scale=12.0
        )

        # Cross-hand chip ledger
        self.balance = {n: float(starting_chips) for n in self.agent_names}
        self.last_delta = {n: 0.0 for n in self.agent_names}

        # PettingZoo env (reset each hand, never recreated)
        self.env = make_env(num_players=NUM_PLAYERS)

        self.hand_number = 0
        self.match_log: list[str] = []   # one entry per completed hand
        self.hand_log:  list[str] = []   # running log for the current hand

        # Per-hand display state (kept fresh via _refresh())
        self.community: list[str] = []   # revealed community card codes (display fmt)
        self.hero_hole: list[str] = []
        self.opp_hole: dict[str, list[str]] = {}
        self.opp_folded: dict[str, bool]    = {}
        self.pot = 0.0
        self.bets: dict[str, float] = {n: 0.0 for n in self.agent_names}
        self.street = "preflop"
        self.actor  = ""
        self.hand_done = False
        self.showdown  = False
        self.winner_text = ""

    def _build_agents(self, styles: list[str], model_path: str | None) -> dict:
        global _ONNX_AGENT, _PT_AGENT
        agents: dict[str, object] = {}
        for idx, style in enumerate(styles):
            name = f"player_{idx + 1}"
            if style == "latest":
                # Priority 1: ONNX model (local dev, after running export_onnx.py)
                if _ONNX_AGENT is None:
                    _ONNX_AGENT = _load_onnx_agent()
                if _ONNX_AGENT is not None:
                    agents[name] = _ONNX_AGENT
                    continue
                # Priority 2: .pt checkpoint with correct 84-dim obs (works on HF Space)
                if _PT_AGENT is None:
                    _PT_AGENT = _load_pt_agent()
                if _PT_AGENT is not None:
                    agents[name] = _PT_AGENT
                    continue
                # Priority 3: heuristic fallback
            fallback = style if style in HEURISTIC_STYLES else "solid_reg"
            agents[name] = HeuristicAgent(style=fallback)
        return agents

    # ── raw env access ─────────────────────────────────────────────────────────

    def _raw_env(self):
        try:
            return self.env.unwrapped.env
        except AttributeError:
            return None

    def _raw_state(self, player_idx: int):
        """Return (raw_obs, raw_legal_actions, action_record) from rlcard internals."""
        raw = self._raw_env()
        if raw is None:
            return None, None, None
        try:
            s = raw.get_state(player_idx)
            return s.get("raw_obs"), s.get("raw_legal_actions"), s.get("action_record")
        except Exception:
            return None, None, None

    def _perfect_info(self) -> tuple[list[str], list[list[str]]]:
        """Return (community_display_codes, hole_cards_per_player_display_codes)."""
        raw = self._raw_env()
        if raw is None:
            return [], [[] for _ in self.agent_names]
        try:
            info = raw.get_perfect_information()
            pub = info.get("public_card") or []
            if isinstance(pub, str):
                pub = [pub]
            community = [_to_display(c) for c in pub]
            hand_cards = info.get("hand_cards") or [[] for _ in self.agent_names]
            holes = [[_to_display(c) for c in hc] for hc in hand_cards]
            return community, holes
        except Exception:
            return [], [[] for _ in self.agent_names]

    def _statuses(self) -> list[str]:
        """Return per-player status strings ('alive', 'folded', 'allin')."""
        raw = self._raw_env()
        if raw is None:
            return ["alive"] * NUM_PLAYERS
        try:
            return [str(p.status).split(".")[-1].lower() for p in raw.game.players]
        except Exception:
            return ["alive"] * NUM_PLAYERS

    # ── display state refresh ──────────────────────────────────────────────────

    def _refresh(self):
        """Read current env state into display fields."""
        pub, holes = self._perfect_info()
        self.community = pub

        street_map = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
        self.street = street_map.get(len(pub), "preflop")

        # Hero hole cards via observation
        hero_obs = self.env.observe(self.human)
        if hero_obs is not None:
            all_vis = _decode_obs_cards(hero_obs["observation"])
            community_set = set(pub)
            hole_cands = [c for c in all_vis if c not in community_set]
            self.hero_hole = hole_cands[:2] if hole_cands else (holes[0] if holes else [])
        elif holes:
            self.hero_hole = holes[0]

        # Pot and per-player chips in from raw obs
        raw_obs, _, _ = self._raw_state(0)
        if raw_obs is not None:
            self.pot = float(raw_obs.get("pot", 0.0))
            chips_in = raw_obs.get("all_chips", [0.0] * NUM_PLAYERS)
            for i, name in enumerate(self.agent_names):
                self.bets[name] = float(chips_in[i]) if i < len(chips_in) else 0.0

        # Folded status
        statuses = self._statuses()
        for i, name in enumerate(self.agent_names):
            if name != self.human:
                self.opp_folded[name] = (statuses[i] == "folded")

        # Current actor
        try:
            self.actor = self.env.agent_selection
        except Exception:
            self.actor = ""

    # ── game flow ──────────────────────────────────────────────────────────────

    def start_hand(self, seed: int | None = None):
        """Reset env and play until the human's first decision point."""
        self.hand_number += 1
        self.hand_done = False
        self.showdown  = False
        self.winner_text = ""
        self.community = []
        self.hero_hole = []
        self.opp_hole   = {n: [] for n in self.agent_names if n != self.human}
        self.opp_folded = {n: False for n in self.agent_names if n != self.human}
        self.pot = 0.0
        self.bets = {n: 0.0 for n in self.agent_names}
        self.last_delta = {n: 0.0 for n in self.agent_names}
        self.hand_log = [f"══ Hand #{self.hand_number} ══"]

        # Patch rlcard's per-hand stack so all-in risks the full session balance.
        # Calling env.reset(seed=…) triggers PettingZoo's _seed() which calls
        # rlcard.make() and creates a brand-new game object, discarding any patch
        # we applied beforehand.  Instead we seed the game's NumPy RNG manually
        # and always call env.reset() without a seed argument, so the existing
        # (patched) game object is reused.
        try:
            game = self.env.unwrapped.env.game
            for i, name in enumerate(self.agent_names):
                game.init_chips[i] = max(2, int(self.balance[name]))
            if seed is not None:
                game.np_random = np.random.RandomState(int(seed))
                game.dealer_id = None   # let init_game pick a fresh dealer
        except Exception:
            pass
        self.env.reset()   # no seed arg → _seed() not called → patch survives
        self._refresh()
        self._auto_play()

    def _auto_play(self):
        """AI agents act sequentially until it is the human's turn or the hand ends."""
        for _ in range(600):  # safety cap (6 players × ~100 actions max)
            if all(self.env.terminations.values()) or all(self.env.truncations.values()):
                self._finish_hand()
                return

            cur = self.env.agent_selection
            if self.env.terminations.get(cur, False) or self.env.truncations.get(cur, False):
                self.env.step(None)
                continue

            if cur == self.human:
                self._refresh()
                return

            # AI agent acts
            obs, _, _, _, _ = self.env.last()
            mask = obs["action_mask"]
            pidx = int(cur.split("_")[1])
            raw_obs, raw_legal, action_record = self._raw_state(pidx)
            statuses = self._statuses()
            agent = self.agents.get(cur)

            if agent is None:
                legal = np.flatnonzero(mask)
                action = int(np.random.choice(legal)) if len(legal) else 1
            elif isinstance(agent, (OnnxPolicyAgent, CheckpointPolicyAgent)):
                # These models were trained on 84-dim obs: base(54) + profile_features(30)
                profile = self.showdown_store.feature_vector(cur)
                full_obs = np.concatenate([obs["observation"].astype(np.float32), profile])
                if isinstance(agent, OnnxPolicyAgent):
                    action, _ = agent.get_action(obs=full_obs, mask=mask)
                else:
                    action_tensor, _ = agent.get_action(obs=full_obs, mask=mask)
                    action = int(action_tensor.item())
            else:
                try:
                    action_tensor, _ = agent.get_action(
                        obs=obs["observation"],
                        mask=mask,
                        raw_obs=raw_obs,
                        raw_legal_actions=raw_legal,
                        action_record=action_record,
                        player_statuses=statuses,
                        showdown_store=self.showdown_store,
                        agent_names=self.agent_names,
                        agent_name=cur,
                    )
                    action = int(action_tensor.item())
                except Exception:
                    legal = np.flatnonzero(mask)
                    action = int(np.random.choice(legal)) if len(legal) else 1

            self.hand_log.append(
                f"  🤖 {cur}: {ACTION_EMOJI.get(action,'')} {ACTION_NAMES.get(action, str(action))}"
            )
            self.env.step(action)

    def human_act(self, action_id: int):
        """Process the human's action, then auto-play remaining AI turns."""
        if self.hand_done:
            return

        cur = self.env.agent_selection
        if cur != self.human:
            self._auto_play()
            return

        obs, _, _, _, _ = self.env.last()
        mask = obs["action_mask"]

        if not mask[action_id]:
            legal = np.flatnonzero(mask)
            action_id = int(legal[0]) if len(legal) else 1

        self.hand_log.append(
            f"  👤 You: {ACTION_EMOJI.get(action_id,'')} {ACTION_NAMES.get(action_id, str(action_id))}"
        )
        self.env.step(action_id)
        self._auto_play()

    def _finish_hand(self):
        """Compute results, update balances, and reveal showdown cards."""
        self.hand_done = True

        # env.rewards is zeroed by _accumulate_rewards() inside the last env.step() call,
        # so it is always empty here.  _cumulative_rewards accumulates throughout the hand
        # (reset on env.reset) and holds the correct net chip changes at hand end.
        rewards = dict(self.env._cumulative_rewards)
        for name in self.agent_names:
            r = float(rewards.get(name, 0.0))
            self.last_delta[name] = r
            self.balance[name] += r

        winner_parts = []
        for name in self.agent_names:
            r = self.last_delta[name]
            if r > 0:
                lbl = "You" if name == self.human else name
                winner_parts.append(f"{lbl} +{r:.0f}")
        self.winner_text = "  |  ".join(winner_parts) if winner_parts else "Pot chopped / all folded"

        # Reveal community cards fully
        pub, holes = self._perfect_info()
        self.community = pub

        # Showdown = 5 community cards and ≥2 live players
        statuses = self._statuses()
        live = sum(1 for s in statuses if s != "folded")
        self.showdown = (len(pub) == 5 and live >= 2)

        # Reveal opponent cards if showdown OR if the opponent is last survivor
        for i, name in enumerate(self.agent_names):
            if name == self.human:
                continue
            if holes and i < len(holes) and holes[i]:
                if self.showdown or statuses[i] != "folded":
                    self.opp_hole[name] = holes[i]

        self.hand_log.append(f"  🏆 {self.winner_text}")
        self.match_log.append("\n".join(self.hand_log))

        # Update showdown profile store (minimal log; runner handles full version)
        try:
            player_status_map = {n: statuses[i] for i, n in enumerate(self.agent_names)}
            hand_cards_by_agent = {
                n: (holes[i] if holes and i < len(holes) else [])
                for i, n in enumerate(self.agent_names)
            }
            empty_log = lambda: {
                "total_actions": 1, "aggressive_actions": 0, "large_bet_actions": 0,
                "call_facing_bet_actions": 0, "preflop_raise": False, "preflop_vpip": False,
                "street_action_counts": {s: 0 for s in ["preflop","flop","turn","river"]},
                "street_aggressive_actions": {s: 0 for s in ["preflop","flop","turn","river"]},
                "fold_to_reraise_observed": 0, "fold_to_reraise_events": 0,
            }
            self.showdown_store.update_from_episode(
                player_logs={n: empty_log() for n in self.agent_names},
                player_statuses=player_status_map,
                public_cards=pub,
                hand_cards_by_agent=hand_cards_by_agent,
            )
        except Exception:
            pass

        self._refresh()

    # ── legal mask ─────────────────────────────────────────────────────────────

    def legal_mask(self) -> list[bool]:
        """Return which of the 5 actions the human can currently take."""
        if self.hand_done:
            return [False] * 5
        try:
            if self.env.agent_selection != self.human:
                return [False] * 5
            obs, _, _, _, _ = self.env.last()
            return [bool(m) for m in obs["action_mask"]]
        except Exception:
            return [False] * 5

    # ── HTML builders ──────────────────────────────────────────────────────────

    def status_html(self) -> str:
        if self.hand_done:
            actor_line = f"<b style='color:#ffd700;'>🏆 {self.winner_text}</b>"
        elif self.actor == self.human:
            actor_line = "<b style='color:#4ade80;'>👤 Your turn to act</b>"
        else:
            actor_line = f"<span style='color:#9ca3af;'>⏳ {self.actor} is acting…</span>"
        st_emoji = STREET_EMOJI.get(self.street, "")
        pot_chips = f"{self.pot:.0f}"
        return (
            f"<div style='background:#0f1e0f;border:1px solid #2d5a2d;"
            f"border-radius:6px;padding:8px;font-size:13px;'>"
            f"{actor_line}"
            f"<div style='color:#9ca3af;margin-top:4px;'>"
            f"{st_emoji} {self.street.title()} &nbsp;|&nbsp; 💰 Pot: {pot_chips} chips"
            f"</div></div>"
        )

    def chip_html(self) -> str:
        rows = ""
        for i, name in enumerate(self.agent_names):
            if name == self.human:
                label = "👤 You (player_0)"
            else:
                sidx = i - 1
                style = self.opp_styles[sidx] if sidx < len(self.opp_styles) else "?"
                label = f"🤖 {name} ({STYLE_LABEL.get(style, style)})"

            bal   = self.balance[name]
            delta = self.last_delta.get(name, 0.0)
            bet   = self.bets.get(name, 0.0)
            folded = self.opp_folded.get(name, False) if name != self.human else False
            is_actor = (name == self.actor and not self.hand_done)

            if delta > 0:
                d_str = f"<span style='color:#4ade80'>+{delta:.0f}</span>"
            elif delta < 0:
                d_str = f"<span style='color:#f87171'>{delta:.0f}</span>"
            else:
                d_str = ""

            row_bg = "rgba(255,215,0,0.12)" if is_actor else ("rgba(255,0,0,0.06)" if folded else "transparent")
            status_tag = " [folded]" if folded else (" [acting]" if is_actor else "")
            rows += (
                f"<tr style='background:{row_bg};'>"
                f"<td style='padding:2px 6px;'>{label}{status_tag}</td>"
                f"<td style='text-align:right;padding:2px 6px;'>{bal:.0f} {d_str}</td>"
                f"<td style='text-align:right;padding:2px 6px;color:#9ca3af;'>{bet:.0f}</td>"
                f"</tr>"
            )
        return (
            "<table style='width:100%;color:#e5e7eb;font-size:12px;"
            "border-collapse:collapse;'>"
            "<tr style='color:#6b7280;font-size:11px;'>"
            "<th style='text-align:left;padding:2px 6px;'>Player</th>"
            "<th style='text-align:right;padding:2px 6px;'>Balance</th>"
            "<th style='text-align:right;padding:2px 6px;'>In pot</th>"
            f"</tr>{rows}</table>"
        )

    def opp_label(self, opp_name: str) -> str:
        i = int(opp_name.split("_")[1]) - 1
        style  = self.opp_styles[i] if i < len(self.opp_styles) else "?"
        bal    = self.balance.get(opp_name, 0)
        delta  = self.last_delta.get(opp_name, 0.0)
        folded = self.opp_folded.get(opp_name, False)
        is_actor = (opp_name == self.actor and not self.hand_done)

        status = "~~folded~~" if folded else ("**← acting**" if is_actor else "")
        delta_str = ""
        if self.hand_done and delta != 0:
            sign = "+" if delta > 0 else ""
            delta_str = f"  ({sign}{delta:.0f})"
        return (
            f"**{opp_name}** — {STYLE_LABEL.get(style, style)}\n"
            f"{bal:.0f} chips{delta_str}  {status}"
        )

    def full_log(self) -> str:
        parts = list(self.match_log)
        if self.hand_log and not self.hand_done:
            parts.append("\n".join(self.hand_log))
        return "\n".join(parts) or "Start a match to see the action log here."


# ── Gradio output builder ──────────────────────────────────────────────────────
#
# Output order (22 values, matching OUTPUTS list below):
#  0  status_html      HTML
#  1  board_gal        Gallery  (community cards, 5 slots)
#  2  hero_gal         Gallery  (hero hole cards, 2 slots)
#  3  opp1_gal … 7    Gallery  (5 opponent hole-card galleries, 2 slots each)
#  8  opp1_md … 12    Markdown (5 opponent info labels)
#  13 chips_html       HTML
#  14 log_box          Textbox
#  15 btn0 … 19       Button interactive states (5 action buttons)
#  20 new_hand_btn     Button interactive state
#  21 game_state       State

def _outputs(gs: GameSession | None, game_state_ref=None):
    empty = []
    no_btn = gr.update(interactive=False)

    if gs is None:
        return (
            gr.update(value="<div style='color:#9ca3af;'>Click <b>Start Match</b> to begin.</div>"),
            empty, empty,
            empty, empty, empty, empty, empty,   # opp galleries
            gr.update(value="—"), gr.update(value="—"), gr.update(value="—"),
            gr.update(value="—"), gr.update(value="—"),
            gr.update(value="<div></div>"),
            "No match in progress.",
            no_btn, no_btn, no_btn, no_btn, no_btn,
            no_btn,
            None,
        )

    # Community cards: dealt cards revealed, remaining slots as backs
    n_revealed = len(gs.community)
    board_gal = _gallery(gs.community, revealed=True) + _gallery([], pad_to=5 - n_revealed)

    # Hero hole cards
    hero_gal = _gallery(gs.hero_hole, revealed=True, pad_to=2)

    # Opponent galleries (face down / face up / folded)
    opp_gals = []
    opp_mds  = []
    for i in range(1, NUM_PLAYERS):
        name   = f"player_{i}"
        folded = gs.opp_folded.get(name, False)
        hole   = gs.opp_hole.get(name, [])

        if gs.hand_done and hole:
            items = _gallery(hole, revealed=True, pad_to=2)   # showdown: reveal cards
        elif folded:
            items = []    # show nothing for folded players (gallery will be empty)
        else:
            items = _gallery([], revealed=False, pad_to=2)    # active: face-down backs
        opp_gals.append(items)
        opp_mds.append(gr.update(value=gs.opp_label(name)))

    # Action button states
    mask = gs.legal_mask()
    btn_updates = [gr.update(interactive=mask[i]) for i in range(5)]

    return (
        gr.update(value=gs.status_html()),
        board_gal,
        hero_gal,
        *opp_gals,
        *opp_mds,
        gr.update(value=gs.chip_html()),
        gs.full_log(),
        *btn_updates,
        gr.update(interactive=gs.hand_done),
        gs,
    )


# ── Gradio event callbacks ─────────────────────────────────────────────────────

def cb_start_match(
    opp1, opp2, opp3, opp4, opp5,
    model_path, chips, game_state
):
    styles = [opp1, opp2, opp3, opp4, opp5]
    mp = model_path.strip() if model_path else None
    gs = GameSession(
        opp_styles=styles,
        model_path=mp if mp else None,
        starting_chips=int(chips),
    )
    gs.start_hand()
    return _outputs(gs)


def cb_new_hand(seed_text, game_state):
    gs: GameSession = game_state
    if gs is None:
        return _outputs(None)
    seed = None
    try:
        seed = int(float(seed_text.strip()))
    except Exception:
        pass
    gs.start_hand(seed=seed)
    return _outputs(gs)


def cb_action(action_id: int, game_state):
    gs: GameSession = game_state
    if gs is None:
        return _outputs(None)
    gs.human_act(action_id)
    return _outputs(gs)


# ── Gradio UI ─────────────────────────────────────────────────────────────────

CSS = """
/* Dark casino theme */
.gradio-container {
    background: linear-gradient(135deg, #0a0f0a 0%, #111811 100%) !important;
    font-family: 'Segoe UI', sans-serif;
}
.gradio-container .block { padding: 3px !important; margin: 2px 0 !important; }
.gradio-container .row   { gap: 6px !important; }

/* Compact card galleries */
.card-gallery { height: 90px !important; min-height: 90px !important; max-height: 90px !important;
    background: rgba(0,0,0,0.3) !important; border: 1px solid #2d5a2d !important;
    border-radius: 6px !important; display: flex !important; justify-content: center !important; }
.card-gallery img { height: 72px !important; width: auto !important; max-width: 52px !important;
    object-fit: contain !important; border-radius: 4px !important; box-shadow: 0 2px 6px rgba(0,0,0,.5) !important; }
.card-gallery .grid-wrap { padding: 3px !important; }

/* Opponent section */
.opp-block { background: rgba(0,0,0,0.25) !important; border: 1px solid #1e3a1e !important;
    border-radius: 8px !important; padding: 4px !important; }

/* Buttons */
.gradio-container button {
    background: linear-gradient(135deg,#ffd700,#ffa500) !important;
    color: #000 !important; font-weight: bold !important;
    border-radius: 6px !important; border: none !important;
    min-height: 32px !important; height: 32px !important;
    font-size: 12px !important; padding: 0 8px !important;
    box-shadow: 0 2px 8px rgba(255,215,0,.3) !important;
}
.gradio-container button.primary:not(:disabled) {
    background: linear-gradient(135deg,#10b981,#059669) !important; color: #fff !important; }
.gradio-container button.secondary:not(:disabled) {
    background: linear-gradient(135deg,#3b82f6,#2563eb) !important; color: #fff !important; }
.gradio-container button:disabled {
    background: linear-gradient(135deg,#4a4a4a,#2a2a2a) !important;
    color: #666 !important; opacity: 0.5 !important; cursor: not-allowed !important; }
.gradio-container button:hover:not(:disabled) { filter: brightness(1.1); transform: translateY(-1px); }

/* Inputs */
.gradio-container input, .gradio-container select {
    background: rgba(0,0,0,0.4) !important; border: 1px solid #2d5a2d !important;
    color: #e5e7eb !important; border-radius: 6px !important; font-size: 12px !important; }
.gradio-container label { color: #9ca3af !important; font-size: 11px !important; }

/* Log textbox */
.gradio-container textarea {
    font-family: monospace !important; font-size: 11px !important; line-height: 1.3 !important;
    background: rgba(0,0,0,0.4) !important; border: 1px solid #2d5a2d !important;
    color: #d1d5db !important; border-radius: 6px !important; }

/* Markdown opponent labels */
.gradio-container .prose { color: #d1d5db !important; font-size: 12px !important; }

h1,h2,h3 { color: #ffd700 !important; text-shadow: 0 0 10px rgba(255,215,0,.3) !important; }
"""

_theme = gr.themes.Base(
    primary_hue="emerald", secondary_hue="amber", neutral_hue="slate",
).set(
    body_background_fill="linear-gradient(135deg,#0a0f0a,#111811)",
    block_background_fill="*neutral_950",
    input_background_fill="*neutral_900",
)

with gr.Blocks(css=CSS, theme=_theme, title="🎰 6-Player Texas Hold'em") as demo:

    game_state = gr.State(value=None)

    # ── Header ─────────────────────────────────────────────────────────────────
    gr.HTML("""
    <div style='text-align:center;padding:8px;background:linear-gradient(135deg,#1e3a20,#0f1e0f);
                border-radius:8px;margin-bottom:6px;border:2px solid #ffd700;'>
      <h1 style='margin:0;font-size:20px;'>🎰 6-Player No-Limit Texas Hold'em</h1>
      <div style='color:#9ca3af;font-size:12px;'>Multi-agent PPO self-play system</div>
    </div>
    """)

    # ── Setup row ──────────────────────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=4):
            gr.HTML("<div style='color:#ffd700;font-size:12px;font-weight:bold;'>Opponent Seats (players 1–5)</div>")
            with gr.Row():
                opp1 = gr.Dropdown(ALL_STYLES, value="aggressive",     label="Seat 1", scale=1)
                opp2 = gr.Dropdown(ALL_STYLES, value="solid_reg",      label="Seat 2", scale=1)
                opp3 = gr.Dropdown(ALL_STYLES, value="loose_passive",  label="Seat 3", scale=1)
                opp4 = gr.Dropdown(ALL_STYLES, value="nit_reg",        label="Seat 4", scale=1)
                opp5 = gr.Dropdown(ALL_STYLES, value="calling_station",label="Seat 5", scale=1)
        with gr.Column(scale=2):
            model_path_in = gr.Textbox(
                label='📂 Checkpoint path (for "Latest Trained Agent")',
                value="multi-agent/outputs/best_hero.pt",
                scale=1,
            )
            with gr.Row():
                chips_in     = gr.Number(label="💰 Starting chips", value=STARTING_CHIPS, precision=0, scale=1)
                start_btn    = gr.Button("🎲 Start Match", variant="primary", scale=1, size="sm")

    with gr.Row():
        seed_in  = gr.Textbox(label="🎲 Seed (optional)", placeholder="random", scale=1)
        new_hand_btn = gr.Button("🎴 New Hand", variant="secondary", scale=1, size="sm", interactive=False)

    gr.HTML("<hr style='border-color:#2d5a2d;margin:4px 0;'>")

    # ── Opponent row ───────────────────────────────────────────────────────────
    gr.HTML("<div style='color:#ef4444;font-size:12px;font-weight:bold;margin:2px 0;'>🤖 Opponents</div>")
    with gr.Row():
        opp_galleries = []
        opp_labels    = []
        for i in range(1, NUM_PLAYERS):
            with gr.Column(scale=1, elem_classes="opp-block"):
                lbl = gr.Markdown(f"**player_{i}**", label="")
                gal = gr.Gallery(columns=2, rows=1, height=90, object_fit="contain",
                                 show_label=False, preview=False, elem_classes="card-gallery")
                opp_labels.append(lbl)
                opp_galleries.append(gal)

    # ── Board ──────────────────────────────────────────────────────────────────
    gr.HTML("<div style='color:#ffd700;font-size:12px;font-weight:bold;margin:4px 0;'>🃏 Community Cards</div>")
    with gr.Row():
        with gr.Column(scale=3):
            board_gal = gr.Gallery(columns=5, rows=1, height=90, object_fit="contain",
                                   show_label=False, preview=False, elem_classes="card-gallery")
        with gr.Column(scale=1):
            status_html = gr.HTML("<div style='color:#9ca3af;'>No game yet.</div>")

    # ── Hero row ───────────────────────────────────────────────────────────────
    gr.HTML("<div style='color:#10b981;font-size:12px;font-weight:bold;margin:4px 0;'>👤 Your Hand (player_0)</div>")
    with gr.Row():
        with gr.Column(scale=1):
            hero_gal = gr.Gallery(columns=2, rows=1, height=90, object_fit="contain",
                                  show_label=False, preview=False, elem_classes="card-gallery")
        with gr.Column(scale=2):
            chips_html = gr.HTML("<div></div>")

    # ── Action buttons ─────────────────────────────────────────────────────────
    gr.HTML("<div style='color:#ffd700;font-size:12px;font-weight:bold;margin:4px 0;'>⚡ Actions</div>")
    with gr.Row():
        action_btns = [
            gr.Button(f"{ACTION_EMOJI[i]} {ACTION_NAMES[i]}", size="sm", interactive=False)
            for i in range(5)
        ]

    # ── Action log ─────────────────────────────────────────────────────────────
    gr.HTML("<div style='color:#9ca3af;font-size:12px;font-weight:bold;margin:4px 0;'>📜 Action Log</div>")
    log_box = gr.Textbox(label="", lines=12, max_lines=12, show_label=False, interactive=False)

    # ── Output list (must match _outputs() return tuple exactly) ───────────────
    OUTPUTS = [
        status_html,                          # 0
        board_gal,                            # 1
        hero_gal,                             # 2
        *opp_galleries,                       # 3-7
        *opp_labels,                          # 8-12
        chips_html,                           # 13
        log_box,                              # 14
        *action_btns,                         # 15-19
        new_hand_btn,                         # 20
        game_state,                           # 21
    ]

    # ── Event wiring ────────────────────────────────────────────────────────────
    start_btn.click(
        fn=cb_start_match,
        inputs=[opp1, opp2, opp3, opp4, opp5, model_path_in, chips_in, game_state],
        outputs=OUTPUTS,
    )

    new_hand_btn.click(
        fn=cb_new_hand,
        inputs=[seed_in, game_state],
        outputs=OUTPUTS,
    )

    for action_id, btn in enumerate(action_btns):
        btn.click(
            fn=lambda gs, aid=action_id: cb_action(aid, gs),
            inputs=[game_state],
            outputs=OUTPUTS,
        )

    # ── Named API endpoint (hidden, for external React/TS frontends) ────────────
    # Callable via POST /gradio_api/call/predict  →  GET /gradio_api/call/predict/{event_id}
    # Body: {"data": ["[...54 or 84 floats...]", "[1,1,0,1,1]"]}  →  {"data": [action_int]}
    with gr.Row(visible=False):
        _api_obs_in  = gr.Textbox(label="obs_json")
        _api_mask_in = gr.Textbox(label="mask_json")
        _api_act_out = gr.Number(label="action")
        _api_trigger = gr.Button()
    _api_trigger.click(
        fn=_predict_fn,
        inputs=[_api_obs_in, _api_mask_in],
        outputs=_api_act_out,
        api_name="predict",
    )


if __name__ == "__main__":
    if not _CARD_DIR.exists():
        print(f"[WARN] Card image directory not found: {_CARD_DIR}")
    demo.launch(server_name="0.0.0.0", server_port=7861, share=False)
