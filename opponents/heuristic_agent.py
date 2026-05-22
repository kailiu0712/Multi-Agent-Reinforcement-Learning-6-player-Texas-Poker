"""Rule-based heuristic opponents for self-play training diversity.

Each HeuristicAgent style (random, loose_passive, tight_passive, calling_station,
nit_reg, solid_reg, aggressive) is parameterized by a config dict (STYLE_CONFIG) that
controls opening thresholds, defend thresholds, aggression weights, and bluff frequency.

Action weights are computed per decision point and converted to a probability
distribution over legal actions.  The agent optionally reacts to action history
(pressure from repeat aggressors) and opponent showdown profiles when those are
available.
"""

import numpy as np
import torch

from hand_evaluator import estimate_postflop_strength, estimate_preflop_strength, infer_big_blind

AGGRESSIVE_ACTIONS = {2, 3, 4}


def _coerce_action_id(action):
    """Normalize an action to an int, unwrapping enum .value if needed."""
    if hasattr(action, "value"):
        return int(action.value)
    return int(action)


def summarize_action_history(action_record):
    """Summarize recent table action history into a pressure signal dict.

    Returns metrics such as table_aggression, pressure (a composite score in [0,1]),
    last_aggressor, and recent aggressive / repeat counts.  Used by HeuristicAgent
    to adjust calling/raising thresholds in response to perceived bluff pressure.
    """
    if not action_record:
        return {
            "pressure": 0.0,
            "table_aggression": 0.0,
            "last_aggressor": None,
            "last_action_id": None,
            "last_aggressor_repeat_count": 0,
            "recent_aggressive_count": 0,
            "recent_repeat_count": 0,
        }

    aggressive_events = []
    aggressive_counts = {}
    for actor, action in action_record:
        action_id = _coerce_action_id(action)
        if action_id in AGGRESSIVE_ACTIONS:
            aggressive_events.append((actor, action_id))
            aggressive_counts[actor] = aggressive_counts.get(actor, 0) + 1

    if not aggressive_events:
        return {
            "pressure": 0.0,
            "table_aggression": 0.0,
            "last_aggressor": None,
            "last_action_id": None,
            "last_aggressor_repeat_count": 0,
            "recent_aggressive_count": 0,
            "recent_repeat_count": 0,
        }

    last_aggressor, last_action_id = aggressive_events[-1]
    last_aggressor_repeat_count = aggressive_counts[last_aggressor]
    recent_window = [(_actor, _coerce_action_id(_action)) for _actor, _action in action_record[-4:]]
    recent_aggressive_count = sum(action_id in AGGRESSIVE_ACTIONS for _, action_id in recent_window)
    recent_repeat_count = sum(
        actor == last_aggressor and action_id in AGGRESSIVE_ACTIONS
        for actor, action_id in recent_window
    )
    table_aggression = len(aggressive_events) / max(len(action_record), 1)
    oversized_bonus = 0.2 if last_action_id in {3, 4} else 0.0
    repeat_bonus = 0.18 * max(0, last_aggressor_repeat_count - 1)
    recent_bonus = 0.10 * max(0, recent_aggressive_count - 1) + 0.08 * max(0, recent_repeat_count - 1)
    pressure = float(np.clip(0.45 * table_aggression + repeat_bonus + recent_bonus + oversized_bonus, 0.0, 1.0))
    return {
        "pressure": pressure,
        "table_aggression": float(table_aggression),
        "last_aggressor": last_aggressor,
        "last_action_id": last_action_id,
        "last_aggressor_repeat_count": int(last_aggressor_repeat_count),
        "recent_aggressive_count": int(recent_aggressive_count),
        "recent_repeat_count": int(recent_repeat_count),
    }


STYLE_CONFIG = {
    "random": {
        "open": {"early": 0.55, "middle": 0.52, "late": 0.48},
        "defend": 0.45,
        "reraise": 0.72,
        "anti_bluff": 0.05,
        "aggression": 0.50,
        "bluff": 0.10,
    },
    "loose_passive": {
        "open": {"early": 0.58, "middle": 0.53, "late": 0.47},
        "defend": 0.48,
        "reraise": 0.82,
        "anti_bluff": 0.08,
        "showdown_react": 0.08,
        "aggression": 0.26,
        "bluff": 0.04,
    },
    "calling_station": {
        "open": {"early": 0.64, "middle": 0.58, "late": 0.50},
        "defend": 0.42,
        "reraise": 0.86,
        "anti_bluff": 0.22,
        "history_react": 0.16,
        "showdown_react": 0.18,
        "aggression": 0.14,
        "bluff": 0.015,
    },
    "tight_passive": {
        "open": {"early": 0.66, "middle": 0.60, "late": 0.52},
        "defend": 0.55,
        "reraise": 0.88,
        "anti_bluff": 0.16,
        "history_react": 0.16,
        "showdown_react": 0.14,
        "aggression": 0.18,
        "bluff": 0.02,
    },
    "nit_reg": {
        "open": {"early": 0.78, "middle": 0.71, "late": 0.60},
        "defend": 0.66,
        "reraise": 0.85,
        "four_bet": 0.93,
        "anti_bluff": 0.30,
        "history_react": 0.24,
        "showdown_react": 0.24,
        "trap_aggression": 0.38,
        "aggression": 0.17,
        "bluff": 0.01,
    },
    "solid_reg": {
        "open": {"early": 0.69, "middle": 0.61, "late": 0.50},
        "defend": 0.58,
        "reraise": 0.79,
        "four_bet": 0.89,
        "anti_bluff": 0.24,
        "history_react": 0.20,
        "showdown_react": 0.20,
        "trap_aggression": 0.44,
        "aggression": 0.31,
        "bluff": 0.025,
    },
    "aggressive": {
        "open": {"early": 0.57, "middle": 0.50, "late": 0.40},
        "defend": 0.45,
        "reraise": 0.70,
        "anti_bluff": 0.12,
        "history_react": 0.08,
        "showdown_react": 0.10,
        "aggression": 0.68,
        "bluff": 0.08,
    },
}


class HeuristicAgent:
    """Rule-based poker agent parameterized by a named play style.

    Supported styles: random, loose_passive, tight_passive, calling_station,
    nit_reg, solid_reg, aggressive.  Each style differs in opening thresholds,
    call-defense aggression, bluff frequency, and reaction to opponent profiling.

    The agent builds a dict of unnormalized weights over legal action IDs at each
    decision point, then samples proportionally (or takes the argmax for deterministic
    evaluation).
    """

    def __init__(self, style, device="cpu"):
        if style not in STYLE_CONFIG:
            raise ValueError(f"Unsupported heuristic style: {style}")
        self.style = style
        self.device = torch.device(device)
        self.cfg = STYLE_CONFIG[style]

    def _strength(self, raw_obs):
        """Return hand strength in [0, 1] for the current street using the chart or heuristic."""
        hand_cards = raw_obs["hand"]
        public_cards = raw_obs["public_cards"]
        num_players = len(raw_obs["stakes"])
        if not public_cards:
            return estimate_preflop_strength(hand_cards, num_players=num_players)
        return estimate_postflop_strength(hand_cards, public_cards, num_players=num_players)

    @staticmethod
    def _position_bucket(raw_obs, player_statuses):
        """Return position label ("early"/"middle"/"late") based on seat index and active player count."""
        num_players = len(raw_obs["stakes"])
        current_player = raw_obs["current_player"]
        if player_statuses:
            active_count = sum(status in {"alive", "allin"} for status in player_statuses)
        else:
            active_count = num_players

        if active_count <= 3:
            return "late"
        if current_player >= num_players - 2:
            return "late"
        if current_player <= 1:
            return "early"
        return "middle"

    @staticmethod
    def _aggressor_profile(action_record, showdown_store, agent_names):
        if showdown_store is None or not action_record or not agent_names:
            return None
        history = summarize_action_history(action_record)
        actor_index = history["last_aggressor"]
        if actor_index is None or actor_index < 0 or actor_index >= len(agent_names):
            return None
        return showdown_store.describe_actor(agent_names[actor_index])

    def _preflop_action_weights(
        self,
        legal_actions,
        raw_obs,
        player_statuses,
        action_record=None,
        showdown_store=None,
        agent_names=None,
    ):
        """Return action weight dict for a preflop decision.

        Considers hand strength, position, pot pressure, action history pressure,
        and optional opponent showdown profiles (bluff/value bias).
        Not-facing-raise branch: open or fold/limp.
        Facing-raise branch: fold, call, or re-raise, scaled by defend/reraise thresholds.
        """
        strength = estimate_preflop_strength(raw_obs["hand"], num_players=len(raw_obs["stakes"]))
        position_bucket = self._position_bucket(raw_obs, player_statuses)
        open_threshold = self.cfg["open"][position_bucket]
        defend_threshold = self.cfg["defend"]
        reraise_threshold = self.cfg["reraise"]
        four_bet_threshold = self.cfg.get("four_bet", min(0.95, reraise_threshold + 0.10))
        anti_bluff = self.cfg.get("anti_bluff", 0.0)
        history_react = self.cfg.get("history_react", 0.0)
        aggression = self.cfg["aggression"]
        trap_aggression = self.cfg.get("trap_aggression", aggression * 0.5)
        bluff = self.cfg["bluff"]
        history = summarize_action_history(action_record)
        showdown_react = self.cfg.get("showdown_react", 0.0)
        aggressor_profile = self._aggressor_profile(action_record, showdown_store, agent_names)
        if aggressor_profile is not None:
            confidence = aggressor_profile["confidence"]
            bluff_bias = aggressor_profile["weak_large_bet_showdown_rate"] * aggressor_profile["aggression_frequency"]
            value_bias = aggressor_profile["strong_large_bet_showdown_rate"]
            loose_bias = aggressor_profile["preflop_looseness"]
        else:
            confidence = 0.0
            bluff_bias = 0.0
            value_bias = 0.0
            loose_bias = 0.0

        all_chips = raw_obs["all_chips"]
        my_chips = raw_obs["my_chips"]
        call_cost = float(max(all_chips) - my_chips)
        pot = float(raw_obs["pot"])
        pot_pressure = call_cost / max(pot + call_cost, 1.0)
        big_blind = infer_big_blind(raw_obs)
        facing_raised_pot = float(max(all_chips)) > big_blind + 1e-6
        effective_stack = float(raw_obs["stakes"][raw_obs["current_player"]])
        stack_pressure = call_cost / max(call_cost + effective_stack, 1.0)
        raise_size_in_bb = call_cost / max(big_blind, 1.0)
        exploit_pressure = min(1.0, max(pot_pressure, (raise_size_in_bb - 1.0) / 4.0))
        bluff_pressure = min(1.0, exploit_pressure + history_react * history["pressure"])
        showdown_bluff_pressure = showdown_react * confidence * min(1.0, bluff_bias + 0.5 * loose_bias)
        showdown_value_pressure = showdown_react * confidence * value_bias
        adjusted_bluff_pressure = min(1.0, bluff_pressure + showdown_bluff_pressure)
        repeat_bluffer = history["last_aggressor_repeat_count"] >= 2

        weights = {action: 0.001 for action in legal_actions}
        raise_level = 3 if strength > open_threshold + 0.10 else 2

        if not facing_raised_pot:
            if strength + bluff >= open_threshold:
                if 1 in weights:
                    weights[1] = 0.8
                if raise_level in weights:
                    weights[raise_level] = 1.5 + aggression * 1.5
                if 4 in weights and strength > four_bet_threshold:
                    weights[4] = 0.15 + aggression * 0.5
            else:
                if 0 in weights:
                    weights[0] = 3.2
                if 1 in weights and call_cost <= 0.0:
                    weights[1] = 1.4
                elif 1 in weights and position_bucket == "late" and strength + bluff >= open_threshold - 0.04:
                    weights[1] = 0.4
        else:
            pressure_threshold = defend_threshold + 0.12 * pot_pressure + 0.06 * stack_pressure
            pressure_threshold = max(
                0.0,
                pressure_threshold
                - anti_bluff * (0.10 + 0.12 * exploit_pressure)
                - history_react * 0.12 * history["pressure"]
                - showdown_bluff_pressure * 0.10
                + showdown_value_pressure * 0.06,
            )
            if strength < pressure_threshold:
                if 0 in weights:
                    weights[0] = 4.4
                if 1 in weights:
                    weights[1] = 0.18 + anti_bluff * 0.2 * adjusted_bluff_pressure
                if repeat_bluffer and strength > pressure_threshold - 0.06 and 1 in weights:
                    weights[1] += 0.35 + anti_bluff * 0.5 * adjusted_bluff_pressure
            elif strength < reraise_threshold:
                if 1 in weights:
                    weights[1] = (
                        2.3
                        + anti_bluff * 2.0 * adjusted_bluff_pressure
                        + history_react * 0.8 * history["pressure"]
                        - showdown_value_pressure * 0.25
                    )
                if 2 in weights and strength > reraise_threshold - 0.10:
                    weights[2] = 0.2 + aggression * 0.25 + anti_bluff * 0.45 * adjusted_bluff_pressure
                if 3 in weights and strength > reraise_threshold - 0.04:
                    weights[3] = 0.12 + aggression * 0.2 + anti_bluff * 0.35 * adjusted_bluff_pressure
                if repeat_bluffer:
                    if 2 in weights and strength > pressure_threshold + 0.03:
                        weights[2] += 0.18 + trap_aggression * 0.6 * min(1.0, history["pressure"] + showdown_bluff_pressure)
                    if 3 in weights and strength > reraise_threshold - 0.10:
                        weights[3] += 0.12 + trap_aggression * 0.45 * min(1.0, history["pressure"] + showdown_bluff_pressure)
            else:
                if 1 in weights:
                    weights[1] = 1.0 + anti_bluff * 0.8 + history_react * 0.35 * history["pressure"] - showdown_value_pressure * 0.15
                if 3 in weights:
                    weights[3] = 0.85 + aggression * 1.1 + anti_bluff * 0.9 * adjusted_bluff_pressure + showdown_bluff_pressure * 0.12
                if 2 in weights:
                    weights[2] = 0.6 + aggression * 0.7 + anti_bluff * 0.6 * adjusted_bluff_pressure
                if 4 in weights and strength > four_bet_threshold:
                    weights[4] = 0.35 + aggression + anti_bluff * 0.45 * adjusted_bluff_pressure
                if repeat_bluffer:
                    if 3 in weights:
                        weights[3] += 0.18 + trap_aggression * 0.6 * min(1.0, history["pressure"] + showdown_bluff_pressure)
                    if 4 in weights and strength > four_bet_threshold - 0.03:
                        weights[4] += 0.10 + trap_aggression * 0.35 * min(1.0, history["pressure"] + showdown_bluff_pressure)
        return weights

    def _postflop_action_weights(
        self,
        legal_actions,
        raw_obs,
        player_statuses,
        action_record=None,
        showdown_store=None,
        agent_names=None,
    ):
        """Return action weight dict for a postflop decision.

        Fold threshold rises with pot pressure; strong hands bet/raise aggressively.
        Repeat aggressors trigger extra defensive raises (trap aggression).
        """
        del player_statuses
        strength = estimate_postflop_strength(
            raw_obs["hand"],
            raw_obs["public_cards"],
            num_players=len(raw_obs["stakes"]),
        )
        anti_bluff = self.cfg.get("anti_bluff", 0.0)
        history_react = self.cfg.get("history_react", 0.0)
        aggression = self.cfg["aggression"]
        bluff = self.cfg["bluff"]
        trap_aggression = self.cfg.get("trap_aggression", aggression * 0.5)
        history = summarize_action_history(action_record)
        showdown_react = self.cfg.get("showdown_react", 0.0)
        aggressor_profile = self._aggressor_profile(action_record, showdown_store, agent_names)
        if aggressor_profile is not None:
            confidence = aggressor_profile["confidence"]
            bluff_bias = aggressor_profile["weak_large_bet_showdown_rate"] * aggressor_profile["aggression_frequency"]
            value_bias = aggressor_profile["strong_large_bet_showdown_rate"]
        else:
            confidence = 0.0
            bluff_bias = 0.0
            value_bias = 0.0

        all_chips = raw_obs["all_chips"]
        my_chips = raw_obs["my_chips"]
        call_cost = float(max(all_chips) - my_chips)
        pot = float(raw_obs["pot"])
        effective_stack = float(raw_obs["stakes"][raw_obs["current_player"]])
        pot_pressure = call_cost / max(pot + call_cost, 1.0)
        stack_pressure = call_cost / max(call_cost + effective_stack, 1.0)
        exploit_pressure = min(1.0, pot_pressure + 0.35 * stack_pressure)
        bluff_pressure = min(1.0, exploit_pressure + history_react * history["pressure"])
        showdown_bluff_pressure = showdown_react * confidence * min(1.0, bluff_bias)
        showdown_value_pressure = showdown_react * confidence * value_bias
        adjusted_bluff_pressure = min(1.0, bluff_pressure + showdown_bluff_pressure)
        repeat_bluffer = history["last_aggressor_repeat_count"] >= 2

        weights = {action: 0.001 for action in legal_actions}

        if call_cost <= 0.0:
            if strength >= 0.75:
                weights[1] = 0.8
                if 3 in weights:
                    weights[3] = 1.7 + aggression
                if 4 in weights and strength > 0.90:
                    weights[4] = 0.6 + aggression
            elif strength >= 0.45:
                weights[1] = 1.6
                if 2 in weights:
                    weights[2] = 0.5 + aggression * 0.7
                if 3 in weights and strength > 0.62:
                    weights[3] = 0.2 + aggression * 0.4
            else:
                weights[1] = 3.0
                if 2 in weights and bluff > 0.04:
                    weights[2] = 0.1 + bluff * 0.8
        else:
            fold_threshold = (
                0.38
                + 0.12 * pot_pressure
                - anti_bluff * (0.08 + 0.08 * exploit_pressure)
                - history_react * 0.10 * history["pressure"]
                - showdown_bluff_pressure * 0.08
                + showdown_value_pressure * 0.08
            )
            if strength < fold_threshold:
                if 0 in weights:
                    weights[0] = 4.2
                weights[1] = 0.2 + anti_bluff * 0.2 * adjusted_bluff_pressure
                if repeat_bluffer and strength > fold_threshold - 0.08:
                    weights[1] += 0.35 + anti_bluff * 0.45 * adjusted_bluff_pressure
            elif strength < 0.72:
                weights[1] = (
                    2.6
                    + anti_bluff * 1.8 * adjusted_bluff_pressure
                    + history_react * 0.7 * history["pressure"]
                    - showdown_value_pressure * 0.30
                )
                if 2 in weights and strength > 0.55:
                    weights[2] = 0.35 + aggression * 0.5 + anti_bluff * 0.45 * adjusted_bluff_pressure
                if 3 in weights and strength > 0.63:
                    weights[3] = 0.18 + aggression * 0.35 + anti_bluff * 0.35 * adjusted_bluff_pressure
                if repeat_bluffer:
                    if 2 in weights and strength > 0.50:
                        weights[2] += 0.12 + trap_aggression * 0.45 * min(1.0, history["pressure"] + showdown_bluff_pressure)
                    if 3 in weights and strength > 0.60:
                        weights[3] += 0.08 + trap_aggression * 0.30 * min(1.0, history["pressure"] + showdown_bluff_pressure)
            else:
                weights[1] = 1.1 + anti_bluff * 0.7 + history_react * 0.30 * history["pressure"] - showdown_value_pressure * 0.12
                if 3 in weights:
                    weights[3] = 1.0 + aggression * 1.8 + anti_bluff * 0.8 * adjusted_bluff_pressure
                if 2 in weights:
                    weights[2] = 0.8 + aggression + anti_bluff * 0.55 * adjusted_bluff_pressure
                if 4 in weights and (strength > 0.92 or stack_pressure > 0.65):
                    weights[4] = 0.5 + aggression * 1.6 + anti_bluff * 0.5 * adjusted_bluff_pressure
                if repeat_bluffer:
                    if 3 in weights:
                        weights[3] += 0.14 + trap_aggression * 0.40 * min(1.0, history["pressure"] + showdown_bluff_pressure)
                    if 4 in weights and (strength > 0.86 or stack_pressure > 0.55):
                        weights[4] += 0.10 + trap_aggression * 0.28 * min(1.0, history["pressure"] + showdown_bluff_pressure)
        return weights

    def _build_action_weights(
        self,
        legal_actions,
        raw_obs,
        player_statuses,
        action_record=None,
        showdown_store=None,
        agent_names=None,
    ):
        if self.style == "random":
            return {action: 1.0 for action in legal_actions}

        stage_name = str(raw_obs["stage"]).split(".")[-1].lower()
        if stage_name == "preflop":
            weights = self._preflop_action_weights(
                legal_actions,
                raw_obs,
                player_statuses,
                action_record=action_record,
                showdown_store=showdown_store,
                agent_names=agent_names,
            )
        else:
            weights = self._postflop_action_weights(
                legal_actions,
                raw_obs,
                player_statuses,
                action_record=action_record,
                showdown_store=showdown_store,
                agent_names=agent_names,
            )

        return {action: max(0.001, weights.get(action, 0.001)) for action in legal_actions}

    def get_action(self, obs, mask, deterministic=False, raw_obs=None, player_statuses=None, **kwargs):
        """Sample an action using style-weighted probabilities over legal moves.

        raw_obs must be provided (the agent ignores the encoded observation vector
        and reads hand/board/chip information directly from the raw observation).
        """
        del obs
        legal_mask = np.asarray(mask, dtype=np.int64)
        legal_actions = np.flatnonzero(legal_mask)
        if legal_actions.size == 0:
            raise ValueError("HeuristicAgent received an empty legal-action mask.")
        if raw_obs is None:
            raise ValueError("HeuristicAgent requires raw_obs for hand-aware decisions.")

        action_weights = self._build_action_weights(
            legal_actions,
            raw_obs,
            player_statuses or [],
            action_record=kwargs.get("action_record"),
            showdown_store=kwargs.get("showdown_store"),
            agent_names=kwargs.get("agent_names"),
        )
        weights = np.asarray([action_weights[action] for action in legal_actions], dtype=np.float64)

        if deterministic:
            action = int(legal_actions[np.argmax(weights)])
        else:
            probs = weights / weights.sum()
            action = int(np.random.choice(legal_actions, p=probs))

        action_tensor = torch.tensor([action], dtype=torch.long, device=self.device)
        log_prob = torch.tensor([0.0], dtype=torch.float32, device=self.device)
        return action_tensor, log_prob
