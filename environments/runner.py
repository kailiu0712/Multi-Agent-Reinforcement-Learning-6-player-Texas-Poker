"""Self-play episode runner and batch collector for PPO training.

SelfPlayRunner owns a single PettingZoo environment and drives it to completion
for one episode at a time.  It handles:
  - Hero seat randomization (hero plays a different seat each episode)
  - Opponent sampling from the OpponentPool
  - Reward shaping penalties/bonuses based on preflop hand strength
  - Showdown profile tracking (per-agent behavioral statistics)
  - Trajectory accumulation (states, actions, log-probs, rewards, dones, masks)
  - Aggregate metric computation (VPIP, PFR, BB/100, win rate, etc.)
"""

from collections import Counter

import numpy as np
import torch

from hand_evaluator import estimate_postflop_strength, estimate_preflop_strength, infer_big_blind
from showdown_profile import ShowdownProfileStore

from .texas_holdem_env import make_env

ACTION_NAMES = {
    0: "fold",
    1: "check_call",
    2: "raise_half_pot",
    3: "raise_full_pot",
    4: "all_in",
}
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K"]
SUITS = ["S", "H", "D", "C"]
AGGRESSIVE_ACTIONS = {2, 3, 4}
STRENGTH_BUCKETS = [
    ("weak", 0.0, 0.40),
    ("marginal", 0.40, 0.58),
    ("strong", 0.58, 0.78),
    ("premium", 0.78, 1.01),
]


class SelfPlayRunner:
    """Manages self-play episode collection and evaluation against the opponent pool.

    A single shared PettingZoo environment is reused across episodes (reset each time).
    One agent seat is randomly chosen as "hero" per episode; all other seats are filled
    by opponents sampled from `opponent_pool` according to `opponent_mix` weights.

    The runner maintains a `training_showdown_store` that persists across training
    episodes so that the hero's observation can include rolling opponent profiles.
    A fresh store is created for each evaluation run to avoid leaking training data.
    """

    def __init__(
        self,
        num_players,
        hero_agent,
        opponent_pool,
        render_mode=None,
        reward_shaping=None,
        showdown_memory=None,
    ):
        self.num_players = num_players
        self.hero_agent = hero_agent
        self.opponent_pool = opponent_pool
        self.render_mode = render_mode
        self.reward_shaping = reward_shaping or {}
        self.showdown_memory = showdown_memory or {}
        self.env = make_env(num_players=num_players, render_mode=render_mode)
        self.agent_names = list(self.env.possible_agents)
        self.training_showdown_store = ShowdownProfileStore(
            agent_names=self.agent_names,
            ema_alpha=self.showdown_memory.get("ema_alpha", 0.18),
            confidence_scale=self.showdown_memory.get("confidence_scale", 12.0),
        )

    def close(self):
        self.env.close()

    @staticmethod
    def _empty_trajectory():
        return {
            "states": [],
            "actions": [],
            "log_probs": [],
            "rewards": [],
            "dones": [],
            "masks": [],
        }

    @staticmethod
    def _empty_player_log():
        return {
            "total_actions": 0,
            "aggressive_actions": 0,
            "large_bet_actions": 0,
            "call_facing_bet_actions": 0,
            "preflop_raise": False,
            "preflop_vpip": False,
            "street_action_counts": {street: 0 for street in ["preflop", "flop", "turn", "river"]},
            "street_aggressive_actions": {street: 0 for street in ["preflop", "flop", "turn", "river"]},
            "fold_to_reraise_observed": 0,
            "fold_to_reraise_events": 0,
        }

    def _augment_state(self, state, agent_name, showdown_store):
        """Append opponent showdown-profile features to the base observation vector.

        The profile vector encodes each opponent's aggression frequency, looseness,
        bluff rate, etc., giving the hero richer context about table dynamics.
        Skipped when hero_observation is disabled in config.
        """
        if not self.showdown_memory.get("hero_observation", True):
            return state
        profile_features = showdown_store.feature_vector(agent_name)
        return np.concatenate([np.asarray(state, dtype=np.float32), profile_features], axis=0)

    def _current_profile_context(self, showdown_store, active_opponents):
        if not active_opponents:
            return {"call_pressure": 0.0, "value_pressure": 0.0}
        profiles = [showdown_store.get_profile(agent_name) for agent_name in active_opponents]
        call_pressure = np.mean(
            [
                profile["call_down_stickiness"] * profile["confidence"]
                for profile in profiles
            ]
        )
        value_pressure = np.mean(
            [
                profile["strong_large_bet_showdown_rate"] * profile["confidence"]
                for profile in profiles
            ]
        )
        return {
            "call_pressure": float(call_pressure),
            "value_pressure": float(value_pressure),
        }

    @staticmethod
    def _decode_cards(obs_vector):
        """Decode the 52-bit one-hot card prefix of the observation into card code strings."""
        cards = []
        card_bits = np.asarray(obs_vector[:52], dtype=np.int64)
        for suit_idx, suit in enumerate(SUITS):
            base = 13 * suit_idx
            for rank_idx, rank in enumerate(RANKS):
                if card_bits[base + rank_idx] == 1:
                    cards.append(f"{rank}{suit}")
        return cards

    @staticmethod
    def _infer_street(obs_vector):
        """Infer the current betting street from the number of set bits in the card prefix."""
        visible_cards = int(np.asarray(obs_vector[:52], dtype=np.int64).sum())
        street_lookup = {
            2: "preflop",
            5: "flop",
            6: "turn",
            7: "river",
        }
        return street_lookup.get(visible_cards, f"unknown_{visible_cards}")

    @staticmethod
    def _enum_name(value):
        return str(value).split(".")[-1].lower()

    def _preflop_shaping_penalty(self, action_id, raw_obs, bb_value):
        return self._preflop_shaping_penalty_with_context(
            action_id=action_id,
            raw_obs=raw_obs,
            bb_value=bb_value,
            hero_preflop_vpip=False,
            hero_preflop_raise=False,
        )

    def _preflop_shaping_penalty_with_context(
        self,
        action_id,
        raw_obs,
        bb_value,
        hero_preflop_vpip=False,
        hero_preflop_raise=False,
        profile_context=None,
    ):
        """Compute a reward shaping adjustment (penalty or bonus) for a preflop action.

        Penalties discourage weak opens, weak calls, and defending too loosely against
        3-bets.  Bonuses reward aggression with strong hands.  Magnitudes are expressed
        in big-blind fractions and scaled by hand-strength deviation from each threshold.
        All thresholds and coefficients are configurable via the reward_shaping config key.

        Returns (shaping_value, reason_string_or_None).
        """
        if not self.reward_shaping.get("enabled", False):
            return 0.0, None

        strength = estimate_preflop_strength(raw_obs["hand"], num_players=self.num_players)
        call_cost = float(max(raw_obs["all_chips"]) - raw_obs["my_chips"])
        facing_raised_pot = float(max(raw_obs["all_chips"])) > bb_value + 1e-6
        weak_open_threshold = self.reward_shaping.get("weak_open_threshold", 0.42)
        weak_open_penalty_bb = self.reward_shaping.get("weak_open_penalty_bb", 0.15)
        weak_call_threshold = self.reward_shaping.get("weak_call_threshold", 0.32)
        weak_call_penalty_bb = self.reward_shaping.get("weak_call_penalty_bb", 0.06)
        dominated_defend_threshold = self.reward_shaping.get("dominated_defend_threshold", 0.46)
        dominated_defend_penalty_bb = self.reward_shaping.get("dominated_defend_penalty_bb", 0.12)
        weak_three_bet_continue_threshold = self.reward_shaping.get("weak_three_bet_continue_threshold", 0.58)
        weak_three_bet_continue_penalty_bb = self.reward_shaping.get("weak_three_bet_continue_penalty_bb", 0.24)
        value_aggression_threshold = self.reward_shaping.get("value_aggression_threshold", 0.72)
        value_aggression_bonus_bb = self.reward_shaping.get("value_aggression_bonus_bb", 0.05)
        value_four_bet_threshold = self.reward_shaping.get("value_four_bet_threshold", 0.84)
        value_four_bet_bonus_bb = self.reward_shaping.get("value_four_bet_bonus_bb", 0.08)
        profile_context = profile_context or {}
        call_pressure = float(profile_context.get("call_pressure", 0.0))
        value_pressure = float(profile_context.get("value_pressure", 0.0))

        penalty = 0.0
        reasons = []
        if action_id in AGGRESSIVE_ACTIONS and not facing_raised_pot and strength < weak_open_threshold:
            severity = (weak_open_threshold - strength) / max(weak_open_threshold, 1e-6)
            multiplier = {2: 1.0, 3: 1.25, 4: 1.5}.get(action_id, 1.0)
            penalty -= bb_value * weak_open_penalty_bb * severity * multiplier * (1.0 + 0.45 * call_pressure)
            reasons.append("weak_preflop_aggression")
        if action_id == 1 and call_cost > 0.0 and strength < weak_call_threshold:
            severity = (weak_call_threshold - strength) / max(weak_call_threshold, 1e-6)
            penalty -= bb_value * weak_call_penalty_bb * severity
            reasons.append("weak_preflop_call")
        if (
            action_id != 0
            and call_cost > 0.0
            and facing_raised_pot
            and hero_preflop_vpip
            and strength < dominated_defend_threshold
        ):
            severity = (dominated_defend_threshold - strength) / max(dominated_defend_threshold, 1e-6)
            penalty -= bb_value * dominated_defend_penalty_bb * severity
            reasons.append("dominated_preflop_continue")
        if (
            action_id != 0
            and call_cost > 0.0
            and facing_raised_pot
            and hero_preflop_raise
            and strength < weak_three_bet_continue_threshold
        ):
            severity = (
                (weak_three_bet_continue_threshold - strength)
                / max(weak_three_bet_continue_threshold, 1e-6)
            )
            penalty -= bb_value * weak_three_bet_continue_penalty_bb * severity * (1.0 + 0.55 * value_pressure)
            reasons.append("weak_continue_vs_3bet")
        if action_id in AGGRESSIVE_ACTIONS and strength >= value_aggression_threshold:
            severity = (strength - value_aggression_threshold) / max(1.0 - value_aggression_threshold, 1e-6)
            multiplier = {2: 0.8, 3: 1.0, 4: 1.2}.get(action_id, 1.0)
            penalty += bb_value * value_aggression_bonus_bb * severity * multiplier
            reasons.append("value_preflop_aggression")
        if action_id == 4 and strength >= value_four_bet_threshold:
            severity = (strength - value_four_bet_threshold) / max(1.0 - value_four_bet_threshold, 1e-6)
            penalty += bb_value * value_four_bet_bonus_bb * severity
            reasons.append("value_all_in_pressure")
        return penalty, ",".join(reasons) if reasons else None

    @staticmethod
    def _strength_bucket(strength):
        for name, lower, upper in STRENGTH_BUCKETS:
            if lower <= strength < upper:
                return name
        return STRENGTH_BUCKETS[-1][0]

    @staticmethod
    def _init_bucket_counter(primary_key, secondary_key):
        return {
            bucket_name: {primary_key: 0, secondary_key: 0}
            for bucket_name, _, _ in STRENGTH_BUCKETS
        }

    @staticmethod
    def _merge_bucket_counter(target, source):
        for bucket_name, counts in source.items():
            for metric_name, value in counts.items():
                target[bucket_name][metric_name] += int(value)

    @staticmethod
    def _summarize_bucket_counter(counter, primary_key, secondary_key):
        summary = {}
        for bucket_name, counts in counter.items():
            primary_value = int(counts[primary_key])
            secondary_value = int(counts[secondary_key])
            rate_key = "rate"
            if primary_key == "opportunities" and secondary_key == "opens":
                rate_key = "open_rate"
            elif primary_key == "faced" and secondary_key == "continued":
                rate_key = "continue_rate"
            summary[bucket_name] = {
                primary_key: primary_value,
                secondary_key: secondary_value,
                rate_key: float(secondary_value / primary_value) if primary_value > 0 else 0.0,
            }
            if primary_key == "faced" and secondary_key == "continued":
                summary[bucket_name]["folded"] = int(primary_value - secondary_value)
                summary[bucket_name]["fold_rate"] = (
                    float((primary_value - secondary_value) / primary_value) if primary_value > 0 else 0.0
                )
        return summary

    @staticmethod
    def _summarize_pfr_bucket_counter(counter):
        summary = {}
        for bucket_name, counts in counter.items():
            opportunities = int(counts["opportunities"])
            raises = int(counts["raises"])
            summary[bucket_name] = {
                "opportunities": opportunities,
                "raises": raises,
                "pfr_rate": float(raises / opportunities) if opportunities > 0 else 0.0,
            }
        return summary

    @staticmethod
    def _build_breakdown(metric_values_by_seat):
        breakdown = {}
        for seat_name, values in metric_values_by_seat.items():
            if not values["returns"]:
                continue
            breakdown[seat_name] = {
                "episodes": len(values["returns"]),
                "mean_return": float(np.mean(values["returns"])),
                "bb_per_100": float(np.mean(values["bb_per_hand"]) * 100.0),
                "win_rate": float(np.mean(values["wins"])),
                "vpip": float(np.mean(values["vpip"])),
                "pfr": float(np.mean(values["pfr"])),
            }
        return breakdown

    def run_episode(
        self,
        opponent_mix,
        seed=None,
        deterministic_hero=False,
        deterministic_opponents=False,
        capture_trace=False,
        apply_reward_shaping=False,
        showdown_store=None,
    ):
        """Run one complete episode and return (trajectory, stats, trace).

        trajectory – dict of lists (states, actions, log_probs, rewards, dones, masks)
                     containing only the hero's transitions, ready for PPO update.
        stats      – dict of episode-level metrics (hero_return, vpip, pfr, etc.).
        trace      – step-by-step record for debugging; None when capture_trace=False.

        Hero seat is chosen uniformly at random each episode.  Reward shaping is
        applied only when apply_reward_shaping=True (i.e. during training, not eval).
        """
        self.env.reset(seed=seed)
        showdown_store = showdown_store or self.training_showdown_store

        hero_name = np.random.choice(self.agent_names)
        seat_agents = {}
        seat_sources = {}
        for agent_name in self.agent_names:
            if agent_name == hero_name:
                seat_agents[agent_name] = self.hero_agent
                seat_sources[agent_name] = "hero"
            else:
                seat_agents[agent_name], seat_sources[agent_name] = self.opponent_pool.sample_opponent(
                    opponent_mix=opponent_mix,
                    hero_agent=self.hero_agent,
                )

        trajectory = self._empty_trajectory()
        pending_hero_transition = False
        episode_returns = {agent: 0.0 for agent in self.agent_names}
        hero_action_count = 0
        hero_aggressive_actions = 0
        hero_fold_actions = 0
        hero_preflop_vpip = False
        hero_preflop_raise = False
        hero_first_preflop_action = False
        open_bucket_counts = self._init_bucket_counter("opportunities", "opens")
        three_bet_bucket_counts = self._init_bucket_counter("faced", "continued")
        pfr_bucket_counts = self._init_bucket_counter("opportunities", "raises")
        showdown_bluff_counts = {"opportunities": 0, "bluffs": 0}
        big_blind = None
        hero_initial_stack = None
        pending_hero_reward_adjustment = 0.0
        player_logs = {agent_name: self._empty_player_log() for agent_name in self.agent_names}
        trace = {
            "seed": seed,
            "hero_name": hero_name,
            "seat_sources": seat_sources,
            "steps": [],
            "showdown_profiles_before": showdown_store.profile_summary(),
        } if capture_trace else None

        step_index = 0
        for agent_name in self.env.agent_iter():
            obs, reward, termination, truncation, _ = self.env.last()
            reward = float(reward)
            done = termination or truncation

            episode_returns[agent_name] += reward

            if agent_name == hero_name and pending_hero_transition:
                trajectory["rewards"].append(reward + pending_hero_reward_adjustment)
                trajectory["dones"].append(float(done))
                pending_hero_transition = False
                pending_hero_reward_adjustment = 0.0

            if done:
                self.env.step(None)
                continue

            mask = np.asarray(obs["action_mask"], dtype=np.int64)
            if not mask.any():
                raise RuntimeError(f"{agent_name} was active with no legal actions.")

            raw_state = self.env.unwrapped.env.get_state(self.env.unwrapped.env.get_player_id())
            raw_obs = raw_state["raw_obs"]
            player_statuses = [self._enum_name(player.status) for player in self.env.unwrapped.env.game.players]
            if big_blind is None:
                big_blind = infer_big_blind(raw_obs)
            if agent_name == hero_name and hero_initial_stack is None:
                hero_initial_stack = float(raw_obs["stakes"][raw_obs["current_player"]] + raw_obs["my_chips"])

            state = np.asarray(obs["observation"], dtype=np.float32)
            policy_state = self._augment_state(state, agent_name, showdown_store)
            is_hero = agent_name == hero_name
            stage_name = self._enum_name(raw_obs["stage"])
            call_cost = max(raw_obs["all_chips"]) - raw_obs["my_chips"]
            agent_log = player_logs[agent_name]
            agent_log["total_actions"] += 1
            if stage_name in agent_log["street_action_counts"]:
                agent_log["street_action_counts"][stage_name] += 1
            action, log_prob = seat_agents[agent_name].get_action(
                policy_state,
                mask,
                deterministic=deterministic_hero if is_hero else deterministic_opponents,
                raw_obs=raw_obs,
                raw_legal_actions=raw_state.get("raw_legal_actions"),
                action_record=raw_state.get("action_record"),
                player_statuses=player_statuses,
                showdown_store=showdown_store,
                agent_names=self.agent_names,
                agent_name=agent_name,
            )

            if int(action.item()) in AGGRESSIVE_ACTIONS:
                agent_log["aggressive_actions"] += 1
                if stage_name in agent_log["street_aggressive_actions"]:
                    agent_log["street_aggressive_actions"][stage_name] += 1
                if int(action.item()) in {3, 4}:
                    agent_log["large_bet_actions"] += 1
            if int(action.item()) == 1 and call_cost > 0:
                agent_log["call_facing_bet_actions"] += 1
            if stage_name == "preflop":
                if int(action.item()) in AGGRESSIVE_ACTIONS:
                    agent_log["preflop_raise"] = True
                    agent_log["preflop_vpip"] = True
                elif int(action.item()) == 1 and call_cost > 0:
                    agent_log["preflop_vpip"] = True
            if stage_name == "preflop" and int(action.item()) == 0 and call_cost > 0 and agent_log["preflop_raise"]:
                agent_log["fold_to_reraise_observed"] += 1
                agent_log["fold_to_reraise_events"] += 1
            elif stage_name == "preflop" and call_cost > 0 and agent_log["preflop_raise"]:
                agent_log["fold_to_reraise_observed"] += 1

            if is_hero:
                trajectory["states"].append(policy_state)
                trajectory["actions"].append(action)
                trajectory["log_probs"].append(log_prob)
                trajectory["masks"].append(mask)
                pending_hero_transition = True
                hero_action_count += 1
                if int(action.item()) in AGGRESSIVE_ACTIONS:
                    hero_aggressive_actions += 1
                if int(action.item()) == 0:
                    hero_fold_actions += 1
                if stage_name == "preflop":
                    preflop_strength = estimate_preflop_strength(raw_obs["hand"], num_players=self.num_players)
                    strength_bucket = self._strength_bucket(preflop_strength)
                    if not hero_first_preflop_action:
                        pfr_bucket_counts[strength_bucket]["opportunities"] += 1
                        if int(action.item()) in AGGRESSIVE_ACTIONS:
                            pfr_bucket_counts[strength_bucket]["raises"] += 1
                        hero_first_preflop_action = True
                    facing_raised_pot = float(max(raw_obs["all_chips"])) > big_blind + 1e-6
                    open_opportunity = not hero_preflop_vpip and not facing_raised_pot
                    faced_three_bet = hero_preflop_raise and facing_raised_pot
                    if open_opportunity:
                        open_bucket_counts[strength_bucket]["opportunities"] += 1
                        if int(action.item()) in AGGRESSIVE_ACTIONS:
                            open_bucket_counts[strength_bucket]["opens"] += 1
                    if faced_three_bet:
                        three_bet_bucket_counts[strength_bucket]["faced"] += 1
                        if int(action.item()) != 0:
                            three_bet_bucket_counts[strength_bucket]["continued"] += 1
                    if int(action.item()) in AGGRESSIVE_ACTIONS:
                        hero_preflop_vpip = True
                        hero_preflop_raise = True
                    elif int(action.item()) == 1 and call_cost > 0:
                        hero_preflop_vpip = True
                    if apply_reward_shaping:
                        active_opponents = [
                            seat_name
                            for seat_name, source in seat_sources.items()
                            if seat_name != hero_name and source != "hero"
                        ]
                        profile_context = self._current_profile_context(showdown_store, active_opponents)
                        shaping_penalty, shaping_reason = self._preflop_shaping_penalty_with_context(
                            int(action.item()),
                            raw_obs,
                            bb_value=big_blind if big_blind is not None else 2.0,
                            hero_preflop_vpip=hero_preflop_vpip,
                            hero_preflop_raise=hero_preflop_raise,
                            profile_context=profile_context,
                        )
                        pending_hero_reward_adjustment += shaping_penalty
                    else:
                        shaping_penalty, shaping_reason = 0.0, None
                else:
                    preflop_strength, strength_bucket = None, None
                    shaping_penalty, shaping_reason = 0.0, None

            if capture_trace:
                legal_actions = [ACTION_NAMES[idx] for idx in np.flatnonzero(mask)]
                step_record = {
                    "step_index": step_index,
                    "actor": agent_name,
                    "actor_source": seat_sources[agent_name],
                    "is_hero": bool(is_hero),
                    "street": self._infer_street(state),
                    "pot": float(raw_obs["pot"]),
                    "call_cost": float(max(raw_obs["all_chips"]) - raw_obs["my_chips"]),
                    "stacks": list(raw_obs["stakes"]),
                    "reward_before_action": reward,
                    "legal_actions": legal_actions,
                    "chosen_action": ACTION_NAMES[int(action.item())],
                }
                if is_hero:
                    step_record["hero_visible_cards"] = self._decode_cards(state)
                    step_record["shaping_penalty"] = float(shaping_penalty)
                    step_record["shaping_reason"] = shaping_reason
                    if preflop_strength is not None:
                        step_record["preflop_strength"] = float(preflop_strength)
                        step_record["strength_bucket"] = strength_bucket
                trace["steps"].append(step_record)
            step_index += 1

            self.env.step(int(action.item()))

        if pending_hero_transition:
            trajectory["rewards"].append(float(self.env.rewards.get(hero_name, 0.0)) + pending_hero_reward_adjustment)
            trajectory["dones"].append(1.0)

        raw_env = self.env.unwrapped.env
        max_return = max(episode_returns.values())
        winners = [agent for agent, value in episode_returns.items() if value == max_return and value > 0.0]
        hero_win_share = 0.0
        if hero_name in winners:
            hero_win_share = 1.0 / len(winners)

        hero_index = int(hero_name.split("_")[-1])
        player_statuses = [self._enum_name(player.status) for player in raw_env.game.players]
        hero_status = player_statuses[hero_index]
        player_status_map = {
            agent_name: player_statuses[idx]
            for idx, agent_name in enumerate(self.agent_names)
        }
        perfect_info = raw_env.get_perfect_information()
        public_cards = perfect_info.get("public_card")
        if public_cards is None:
            public_cards = []
        elif isinstance(public_cards, str):
            public_cards = [public_cards]
        live_players = [agent_name for agent_name, status in player_status_map.items() if status != "folded"]
        true_showdown = len(public_cards) == 5 and len(live_players) >= 2
        hand_cards_by_agent = {}
        for idx, agent_name in enumerate(self.agent_names):
            hand_cards_by_agent[agent_name] = perfect_info.get("hand_cards", [[] for _ in self.agent_names])[idx]
        showdown_store.update_from_episode(
            player_logs=player_logs,
            player_statuses=player_status_map,
            public_cards=public_cards,
            hand_cards_by_agent=hand_cards_by_agent,
        )
        final_stage = self._enum_name(raw_env.game.stage)
        positive_return = float(episode_returns[hero_name] > 0.0)
        showdown_reached = float(hero_status != "folded" and true_showdown)
        saw_flop = float(hero_status != "folded" and len(public_cards) >= 3)
        aggression_rate = float(hero_aggressive_actions / hero_action_count) if hero_action_count else 0.0
        fold_rate = float(hero_fold_actions / hero_action_count) if hero_action_count else 0.0
        initial_stack = hero_initial_stack if hero_initial_stack is not None else 100.0
        roi = float(episode_returns[hero_name] / max(initial_stack, 1.0))
        bb_value = big_blind if big_blind not in (None, 0.0) else 2.0
        hero_final_strength = None
        if showdown_reached and hand_cards_by_agent.get(hero_name):
            hero_final_strength = estimate_postflop_strength(
                hand_cards_by_agent[hero_name],
                public_cards,
                num_players=self.num_players,
            )
            if player_logs[hero_name]["large_bet_actions"] > 0:
                showdown_bluff_counts["opportunities"] += 1
                if hero_final_strength < 0.45:
                    showdown_bluff_counts["bluffs"] += 1

        stats = {
            "hero_name": hero_name,
            "hero_return": float(episode_returns[hero_name]),
            "mean_abs_return": abs(float(episode_returns[hero_name])),
            "win_rate": float(hero_win_share),
            "hero_actions": hero_action_count,
            "opponent_sources": Counter(source for seat, source in seat_sources.items() if seat != hero_name),
            "positive_return": positive_return,
            "bb_per_hand": float(episode_returns[hero_name] / bb_value),
            "roi": roi,
            "vpip": float(hero_preflop_vpip),
            "pfr": float(hero_preflop_raise),
            "aggression_rate": aggression_rate,
            "fold_rate": fold_rate,
            "showdown_rate": showdown_reached,
            "saw_flop_rate": saw_flop,
            "showdown_bluff_counts": showdown_bluff_counts,
            "showdown_bluff_rate": (
                float(showdown_bluff_counts["bluffs"] / showdown_bluff_counts["opportunities"])
                if showdown_bluff_counts["opportunities"] > 0
                else 0.0
            ),
            "pfr_strength_bucket_counts": pfr_bucket_counts,
            "open_strength_bucket_counts": open_bucket_counts,
            "continue_vs_3bet_bucket_counts": three_bet_bucket_counts,
            "pfr_by_strength_bucket": self._summarize_pfr_bucket_counter(pfr_bucket_counts),
            "open_strength_buckets": self._summarize_bucket_counter(
                open_bucket_counts,
                primary_key="opportunities",
                secondary_key="opens",
            ),
            "continue_vs_3bet_strength_buckets": self._summarize_bucket_counter(
                three_bet_bucket_counts,
                primary_key="faced",
                secondary_key="continued",
            ),
        }
        if capture_trace:
            trace["final_returns"] = {agent: float(value) for agent, value in episode_returns.items()}
            trace["winners"] = winners
            trace["hero_return"] = float(episode_returns[hero_name])
            trace["hero_win_share"] = float(hero_win_share)
            trace["hero_action_count"] = hero_action_count
            trace["hero_status"] = hero_status
            trace["final_stage"] = final_stage
            trace["public_cards"] = public_cards
            trace["big_blind"] = bb_value
            trace["hero_initial_stack"] = initial_stack
            trace["num_steps"] = len(trace["steps"])
            trace["showdown_profiles_after"] = showdown_store.profile_summary()
            trace["hero_final_strength"] = hero_final_strength
        return trajectory, stats, trace

    def collect_batch(self, num_episodes, opponent_mix, min_hero_transitions=0, seed=None):
        """Collect training episodes and return (batch_tensors, aggregate_metrics).

        Runs at least num_episodes episodes and continues until min_hero_transitions
        hero transitions have been gathered (useful when heroes fold often).
        Reward shaping is enabled here (training mode).

        batch_tensors is a dict of stacked PyTorch tensors ready for PPO update.
        aggregate_metrics aggregates hero stats across all collected episodes.
        """
        batch_trajectory = self._empty_trajectory()
        return_history = []
        abs_return_history = []
        win_history = []
        action_history = []
        positive_return_history = []
        bb_per_hand_history = []
        roi_history = []
        vpip_history = []
        pfr_history = []
        aggression_history = []
        fold_history = []
        showdown_history = []
        flop_history = []
        showdown_bluff_totals = {"opportunities": 0, "bluffs": 0}
        seat_history = Counter()
        opponent_source_counts = Counter()
        seat_metric_values = {
            seat_name: {"returns": [], "bb_per_hand": [], "wins": [], "vpip": [], "pfr": []}
            for seat_name in self.agent_names
        }
        open_bucket_totals = self._init_bucket_counter("opportunities", "opens")
        three_bet_bucket_totals = self._init_bucket_counter("faced", "continued")
        pfr_bucket_totals = self._init_bucket_counter("opportunities", "raises")
        episodes_collected = 0

        while True:
            episode_seed = None if seed is None else seed + episodes_collected
            trajectory, episode_stats, _ = self.run_episode(
                opponent_mix=opponent_mix,
                seed=episode_seed,
                deterministic_hero=False,
                deterministic_opponents=False,
                apply_reward_shaping=self.reward_shaping.get("enabled", False),
                showdown_store=self.training_showdown_store,
            )
            episodes_collected += 1

            return_history.append(episode_stats["hero_return"])
            abs_return_history.append(episode_stats["mean_abs_return"])
            win_history.append(episode_stats["win_rate"])
            action_history.append(episode_stats["hero_actions"])
            positive_return_history.append(episode_stats["positive_return"])
            bb_per_hand_history.append(episode_stats["bb_per_hand"])
            roi_history.append(episode_stats["roi"])
            vpip_history.append(episode_stats["vpip"])
            pfr_history.append(episode_stats["pfr"])
            aggression_history.append(episode_stats["aggression_rate"])
            fold_history.append(episode_stats["fold_rate"])
            showdown_history.append(episode_stats["showdown_rate"])
            flop_history.append(episode_stats["saw_flop_rate"])
            showdown_bluff_totals["opportunities"] += episode_stats["showdown_bluff_counts"]["opportunities"]
            showdown_bluff_totals["bluffs"] += episode_stats["showdown_bluff_counts"]["bluffs"]
            seat_history[episode_stats["hero_name"]] += 1
            opponent_source_counts.update(episode_stats["opponent_sources"])
            seat_metric_values[episode_stats["hero_name"]]["returns"].append(episode_stats["hero_return"])
            seat_metric_values[episode_stats["hero_name"]]["bb_per_hand"].append(episode_stats["bb_per_hand"])
            seat_metric_values[episode_stats["hero_name"]]["wins"].append(episode_stats["win_rate"])
            seat_metric_values[episode_stats["hero_name"]]["vpip"].append(episode_stats["vpip"])
            seat_metric_values[episode_stats["hero_name"]]["pfr"].append(episode_stats["pfr"])
            self._merge_bucket_counter(pfr_bucket_totals, episode_stats["pfr_strength_bucket_counts"])
            self._merge_bucket_counter(open_bucket_totals, episode_stats["open_strength_bucket_counts"])
            self._merge_bucket_counter(three_bet_bucket_totals, episode_stats["continue_vs_3bet_bucket_counts"])

            for key in batch_trajectory:
                batch_trajectory[key].extend(trajectory[key])

            enough_episodes = episodes_collected >= num_episodes
            enough_transitions = (
                len(batch_trajectory["states"]) >= min_hero_transitions if min_hero_transitions > 0 else True
            )

            if enough_episodes and enough_transitions:
                break

        batch_tensors = self._to_tensor(batch_trajectory)
        metrics = {
            "mean_return": float(np.mean(return_history)) if return_history else 0.0,
            "mean_abs_return": float(np.mean(abs_return_history)) if abs_return_history else 0.0,
            "win_rate": float(np.mean(win_history)) if win_history else 0.0,
            "episodes": episodes_collected,
            "transitions": int(len(batch_trajectory["states"])),
            "mean_actions": float(np.mean(action_history)) if action_history else 0.0,
            "positive_return_rate": float(np.mean(positive_return_history)) if positive_return_history else 0.0,
            "bb_per_hand": float(np.mean(bb_per_hand_history)) if bb_per_hand_history else 0.0,
            "bb_per_100": float(np.mean(bb_per_hand_history) * 100.0) if bb_per_hand_history else 0.0,
            "roi": float(np.mean(roi_history)) if roi_history else 0.0,
            "vpip": float(np.mean(vpip_history)) if vpip_history else 0.0,
            "pfr": float(np.mean(pfr_history)) if pfr_history else 0.0,
            "aggression_rate": float(np.mean(aggression_history)) if aggression_history else 0.0,
            "fold_rate": float(np.mean(fold_history)) if fold_history else 0.0,
            "showdown_rate": float(np.mean(showdown_history)) if showdown_history else 0.0,
            "saw_flop_rate": float(np.mean(flop_history)) if flop_history else 0.0,
            "showdown_bluff_rate": (
                float(showdown_bluff_totals["bluffs"] / showdown_bluff_totals["opportunities"])
                if showdown_bluff_totals["opportunities"] > 0
                else 0.0
            ),
            "hero_seat_counts": dict(seat_history),
            "opponent_source_counts": dict(opponent_source_counts),
            "hero_seat_breakdown": self._build_breakdown(seat_metric_values),
            "opponent_source_mix": {
                source: count / max(1, episodes_collected * (self.num_players - 1))
                for source, count in opponent_source_counts.items()
            },
            "showdown_profile_snapshot": self.training_showdown_store.profile_summary(),
            "pfr_by_strength_bucket": self._summarize_pfr_bucket_counter(pfr_bucket_totals),
            "open_strength_buckets": self._summarize_bucket_counter(
                open_bucket_totals,
                primary_key="opportunities",
                secondary_key="opens",
            ),
            "continue_vs_3bet_strength_buckets": self._summarize_bucket_counter(
                three_bet_bucket_totals,
                primary_key="faced",
                secondary_key="continued",
            ),
        }
        return batch_tensors, metrics

    def evaluate(self, num_episodes, opponent_mix, seed=None, deterministic_hero=True, capture_last_episode=False):
        """Run num_episodes evaluation episodes and return (metrics_dict, last_trace).

        Uses a fresh showdown store so training profiles don't influence evaluation.
        Hero acts deterministically by default (greedy policy).  No reward shaping.
        The last episode's step-by-step trace is captured when capture_last_episode=True.
        """
        return_history = []
        abs_return_history = []
        win_history = []
        action_history = []
        positive_return_history = []
        bb_per_hand_history = []
        roi_history = []
        vpip_history = []
        pfr_history = []
        aggression_history = []
        fold_history = []
        showdown_history = []
        flop_history = []
        showdown_bluff_totals = {"opportunities": 0, "bluffs": 0}
        seat_history = Counter()
        opponent_source_counts = Counter()
        seat_metric_values = {
            seat_name: {"returns": [], "bb_per_hand": [], "wins": [], "vpip": [], "pfr": []}
            for seat_name in self.agent_names
        }
        open_bucket_totals = self._init_bucket_counter("opportunities", "opens")
        three_bet_bucket_totals = self._init_bucket_counter("faced", "continued")
        pfr_bucket_totals = self._init_bucket_counter("opportunities", "raises")
        latest_trace = None
        eval_showdown_store = self.training_showdown_store.clone_empty()

        for episode_idx in range(num_episodes):
            episode_seed = None if seed is None else seed + episode_idx
            _, episode_stats, trace = self.run_episode(
                opponent_mix=opponent_mix,
                seed=episode_seed,
                deterministic_hero=deterministic_hero,
                deterministic_opponents=False,
                capture_trace=capture_last_episode and episode_idx == (num_episodes - 1),
                showdown_store=eval_showdown_store,
            )
            return_history.append(episode_stats["hero_return"])
            abs_return_history.append(episode_stats["mean_abs_return"])
            win_history.append(episode_stats["win_rate"])
            action_history.append(episode_stats["hero_actions"])
            positive_return_history.append(episode_stats["positive_return"])
            bb_per_hand_history.append(episode_stats["bb_per_hand"])
            roi_history.append(episode_stats["roi"])
            vpip_history.append(episode_stats["vpip"])
            pfr_history.append(episode_stats["pfr"])
            aggression_history.append(episode_stats["aggression_rate"])
            fold_history.append(episode_stats["fold_rate"])
            showdown_history.append(episode_stats["showdown_rate"])
            flop_history.append(episode_stats["saw_flop_rate"])
            showdown_bluff_totals["opportunities"] += episode_stats["showdown_bluff_counts"]["opportunities"]
            showdown_bluff_totals["bluffs"] += episode_stats["showdown_bluff_counts"]["bluffs"]
            seat_history[episode_stats["hero_name"]] += 1
            opponent_source_counts.update(episode_stats["opponent_sources"])
            seat_metric_values[episode_stats["hero_name"]]["returns"].append(episode_stats["hero_return"])
            seat_metric_values[episode_stats["hero_name"]]["bb_per_hand"].append(episode_stats["bb_per_hand"])
            seat_metric_values[episode_stats["hero_name"]]["wins"].append(episode_stats["win_rate"])
            seat_metric_values[episode_stats["hero_name"]]["vpip"].append(episode_stats["vpip"])
            seat_metric_values[episode_stats["hero_name"]]["pfr"].append(episode_stats["pfr"])
            self._merge_bucket_counter(pfr_bucket_totals, episode_stats["pfr_strength_bucket_counts"])
            self._merge_bucket_counter(open_bucket_totals, episode_stats["open_strength_bucket_counts"])
            self._merge_bucket_counter(three_bet_bucket_totals, episode_stats["continue_vs_3bet_bucket_counts"])
            if trace is not None:
                latest_trace = trace

        return {
            "mean_return": float(np.mean(return_history)) if return_history else 0.0,
            "mean_abs_return": float(np.mean(abs_return_history)) if abs_return_history else 0.0,
            "win_rate": float(np.mean(win_history)) if win_history else 0.0,
            "episodes": num_episodes,
            "mean_actions": float(np.mean(action_history)) if action_history else 0.0,
            "positive_return_rate": float(np.mean(positive_return_history)) if positive_return_history else 0.0,
            "bb_per_hand": float(np.mean(bb_per_hand_history)) if bb_per_hand_history else 0.0,
            "bb_per_100": float(np.mean(bb_per_hand_history) * 100.0) if bb_per_hand_history else 0.0,
            "roi": float(np.mean(roi_history)) if roi_history else 0.0,
            "vpip": float(np.mean(vpip_history)) if vpip_history else 0.0,
            "pfr": float(np.mean(pfr_history)) if pfr_history else 0.0,
            "aggression_rate": float(np.mean(aggression_history)) if aggression_history else 0.0,
            "fold_rate": float(np.mean(fold_history)) if fold_history else 0.0,
            "showdown_rate": float(np.mean(showdown_history)) if showdown_history else 0.0,
            "saw_flop_rate": float(np.mean(flop_history)) if flop_history else 0.0,
            "showdown_bluff_rate": (
                float(showdown_bluff_totals["bluffs"] / showdown_bluff_totals["opportunities"])
                if showdown_bluff_totals["opportunities"] > 0
                else 0.0
            ),
            "hero_seat_counts": dict(seat_history),
            "opponent_source_counts": dict(opponent_source_counts),
            "hero_seat_breakdown": self._build_breakdown(seat_metric_values),
            "opponent_source_mix": {
                source: count / max(1, num_episodes * (self.num_players - 1))
                for source, count in opponent_source_counts.items()
            },
            "showdown_profile_snapshot": eval_showdown_store.profile_summary(),
            "pfr_by_strength_bucket": self._summarize_pfr_bucket_counter(pfr_bucket_totals),
            "open_strength_buckets": self._summarize_bucket_counter(
                open_bucket_totals,
                primary_key="opportunities",
                secondary_key="opens",
            ),
            "continue_vs_3bet_strength_buckets": self._summarize_bucket_counter(
                three_bet_bucket_totals,
                primary_key="faced",
                secondary_key="continued",
            ),
        }, latest_trace

    def _to_tensor(self, batch):
        """Convert list-based trajectory buffers to stacked PyTorch tensors on hero_agent.device."""
        if not batch["states"]:
            empty_float = torch.empty(0, dtype=torch.float32, device=self.hero_agent.device)
            empty_long = torch.empty(0, dtype=torch.long, device=self.hero_agent.device)
            empty_bool = torch.empty(0, dtype=torch.bool, device=self.hero_agent.device)
            return {
                "states": empty_float.view(0, 0),
                "actions": empty_long,
                "log_probs": empty_float,
                "rewards": empty_float,
                "dones": empty_float,
                "masks": empty_bool.view(0, 0),
            }

        device = self.hero_agent.device
        return {
            "states": torch.as_tensor(np.stack(batch["states"]), dtype=torch.float32, device=device),
            "actions": torch.cat(batch["actions"]).to(device),
            "log_probs": torch.cat(batch["log_probs"]).to(device),
            "rewards": torch.as_tensor(batch["rewards"], dtype=torch.float32, device=device),
            "dones": torch.as_tensor(batch["dones"], dtype=torch.float32, device=device),
            "masks": torch.as_tensor(np.stack(batch["masks"]), dtype=torch.bool, device=device),
        }
