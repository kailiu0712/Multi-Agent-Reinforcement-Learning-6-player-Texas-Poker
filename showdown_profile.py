"""Per-agent behavioral profiling updated via exponential moving average (EMA).

ShowdownProfileStore tracks statistics like preflop looseness, aggression frequency,
and bluff-at-showdown rate for every seat.  After each episode that reaches a
showdown the profiles are updated via EMA so recent episodes are weighted more.

These profiles serve two purposes:
  1. They are appended to the hero's observation vector (via feature_vector) so the
     policy can adapt its strategy based on observed opponent tendencies.
  2. HeuristicAgent uses them to adjust calling/raising thresholds dynamically.

A "confidence" field (capped at 1.0) scales linearly with showdown count so that
early-game profiles with few data points are treated as near-neutral rather than
authoritative.
"""

import copy

import numpy as np

from hand_evaluator import estimate_postflop_strength, estimate_preflop_strength


PROFILE_FEATURE_KEYS = [
    "weak_large_bet_showdown_rate",
    "strong_large_bet_showdown_rate",
    "preflop_looseness",
    "call_down_stickiness",
    "aggression_frequency",
    "confidence",
]

REVEALED_PROFILE_KEYS = [
    "weak_large_bet_showdown_rate",
    "strong_large_bet_showdown_rate",
    "preflop_looseness",
    "call_down_stickiness",
    "aggression_frequency",
    "preflop_raise_showdown_rate",
    "fold_to_reraise_rate",
    "preflop_aggression_rate",
    "flop_aggression_rate",
    "turn_aggression_rate",
    "river_aggression_rate",
]

STREET_KEYS = ["preflop", "flop", "turn", "river"]


def showdown_feature_dim(num_players):
    """Return the total number of opponent profile feature dimensions appended to the observation."""
    return max(0, num_players - 1) * len(PROFILE_FEATURE_KEYS)


def _empty_profile():
    return {
        "showdown_count": 0,
        "observed_hands": 0,
        "weak_large_bet_showdown_rate": 0.0,
        "strong_large_bet_showdown_rate": 0.0,
        "preflop_looseness": 0.0,
        "call_down_stickiness": 0.0,
        "aggression_frequency": 0.0,
        "preflop_raise_showdown_rate": 0.0,
        "fold_to_reraise_rate": 0.0,
        "preflop_aggression_rate": 0.0,
        "flop_aggression_rate": 0.0,
        "turn_aggression_rate": 0.0,
        "river_aggression_rate": 0.0,
    }


class ShowdownProfileStore:
    """Tracks and updates per-agent behavioral profiles across episodes.

    ema_alpha controls how quickly profiles adapt: higher = faster adaptation
    to recent behavior but less stable estimates (0.18 ≈ ~6-episode half-life).
    confidence_scale is the number of showdowns needed to reach full confidence.
    """

    def __init__(self, agent_names, ema_alpha=0.18, confidence_scale=12.0):
        self.agent_names = list(agent_names)
        self.ema_alpha = float(ema_alpha)
        self.confidence_scale = float(confidence_scale)
        self.reset()

    def reset(self):
        self._profiles = {agent_name: _empty_profile() for agent_name in self.agent_names}

    def clone_empty(self):
        return ShowdownProfileStore(
            agent_names=self.agent_names,
            ema_alpha=self.ema_alpha,
            confidence_scale=self.confidence_scale,
        )

    def snapshot(self):
        return copy.deepcopy(self._profiles)

    def _update_rate(self, agent_name, key, observed_value):
        profile = self._profiles[agent_name]
        old_value = float(profile[key])
        profile[key] = (1.0 - self.ema_alpha) * old_value + self.ema_alpha * float(observed_value)

    def _profile_with_confidence(self, agent_name):
        profile = copy.deepcopy(self._profiles[agent_name])
        profile["confidence"] = float(
            min(1.0, profile["showdown_count"] / max(self.confidence_scale, 1.0))
        )
        return profile

    def get_profile(self, agent_name):
        return self._profile_with_confidence(agent_name)

    def feature_vector(self, viewer_name):
        """Return a flat float32 array of opponent profile features as seen by viewer_name.

        Excludes the viewer's own profile.  Features are ordered by agent_name,
        skipping viewer_name.  Length = (num_players - 1) * len(PROFILE_FEATURE_KEYS).
        """
        values = []
        for agent_name in self.agent_names:
            if agent_name == viewer_name:
                continue
            profile = self._profile_with_confidence(agent_name)
            values.extend(float(profile[key]) for key in PROFILE_FEATURE_KEYS)
        return np.asarray(values, dtype=np.float32)

    def profile_summary(self):
        return {agent_name: self._profile_with_confidence(agent_name) for agent_name in self.agent_names}

    def describe_actor(self, agent_name):
        if agent_name is None:
            return None
        return self._profile_with_confidence(agent_name)

    def update_from_episode(self, player_logs, player_statuses, public_cards, hand_cards_by_agent):
        """Update profiles from one completed episode via EMA.

        Aggression and street-level stats are updated for every agent every episode.
        Showdown-specific stats (bluff rate, looseness, call-down stickiness) are only
        updated when the hand reaches a true showdown (5 public cards, ≥ 2 live players).
        """
        for agent_name in self.agent_names:
            profile = self._profiles[agent_name]
            profile["observed_hands"] += 1
            log = player_logs[agent_name]
            if log["fold_to_reraise_observed"] > 0:
                fold_rate = log["fold_to_reraise_events"] / max(log["fold_to_reraise_observed"], 1)
                self._update_rate(agent_name, "fold_to_reraise_rate", fold_rate)

            total_actions = max(log["total_actions"], 1)
            self._update_rate(agent_name, "aggression_frequency", log["aggressive_actions"] / total_actions)
            for street_key in STREET_KEYS:
                action_count = log["street_action_counts"][street_key]
                if action_count > 0:
                    self._update_rate(
                        agent_name,
                        f"{street_key}_aggression_rate",
                        log["street_aggressive_actions"][street_key] / action_count,
                    )

        if len(public_cards) != 5:
            return

        live_players = [
            agent_name
            for agent_name, status in player_statuses.items()
            if status != "folded"
        ]
        if len(live_players) < 2:
            return

        for agent_name in self.agent_names:
            status = player_statuses.get(agent_name, "")
            if status == "folded":
                continue

            hand_cards = hand_cards_by_agent.get(agent_name)
            if not hand_cards:
                continue

            profile = self._profiles[agent_name]
            log = player_logs[agent_name]
            profile["showdown_count"] += 1

            num_players = len(player_statuses)
            preflop_strength = estimate_preflop_strength(hand_cards, num_players=num_players)
            final_strength = estimate_postflop_strength(hand_cards, public_cards, num_players=num_players)
            preflop_loose = float(log["preflop_vpip"] and preflop_strength < 0.40)
            self._update_rate(agent_name, "preflop_looseness", preflop_loose)
            self._update_rate(agent_name, "preflop_raise_showdown_rate", float(log["preflop_raise"]))

            if log["large_bet_actions"] > 0:
                self._update_rate(agent_name, "weak_large_bet_showdown_rate", float(final_strength < 0.45))
                self._update_rate(agent_name, "strong_large_bet_showdown_rate", float(final_strength > 0.75))

            if log["call_facing_bet_actions"] > 0:
                self._update_rate(
                    agent_name,
                    "call_down_stickiness",
                    float(final_strength >= 0.50 or log["large_bet_actions"] > 0),
                )
