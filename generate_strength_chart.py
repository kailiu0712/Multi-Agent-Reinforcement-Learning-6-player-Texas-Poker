"""Generate an offline Monte Carlo hand-strength chart for Texas Hold'em.

The chart is saved as strength_chart.json and consumed by hand_evaluator.py
during training/evaluation to provide fast, reproducible equity lookups
without repeated simulation at runtime.

Basic usage (uses the CONFIG defaults below):
    python generate_strength_chart.py

Override any parameter from the command line, e.g.:
    python generate_strength_chart.py --seed 42 --postflop-samples-per-stage 10000
    python generate_strength_chart.py --player-counts 2,6 --preflop-samples-per-class 200
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from hand_evaluator import (
    FULL_DECK,
    best_hand_score,
    canonical_preflop_key,
    normalize_card,
    postflop_feature_keys,
)


# ── CONFIG ────────────────────────────────────────────────────────────────────
# Edit these values to change chart settings without using CLI flags.
# All of them can also be overridden at the command line (see --help).

SEED = 13
PLAYER_COUNTS = list(range(2, 9))      # table sizes to generate charts for: [2..8]
PREFLOP_SAMPLES_PER_CLASS = 96         # Monte Carlo rollouts per canonical preflop bucket (e.g. "AKs")
POSTFLOP_SAMPLES_PER_STAGE = 5000      # random (hand, board) draws per stage × player-count cell
OUTPUT_PATH = Path(__file__).with_name("strength_chart.json")

# ─────────────────────────────────────────────────────────────────────────────

# Fixed mapping: street name → number of public cards dealt by that street.
STAGE_CARD_COUNTS = {
    "flop": 3,
    "turn": 4,
    "river": 5,
}


def sample_equity(world_rng, hero_cards, public_cards, num_players):
    """Simulate one random runout and return hero's equity share.

    Returns 1/k if hero is in a k-way tie for best hand, 0.0 otherwise.
    Completes the board randomly from the remaining deck and deals two
    hole cards to each of (num_players - 1) opponents.
    """
    hero_cards = [normalize_card(card) for card in hero_cards]
    public_cards = [normalize_card(card) for card in public_cards]
    unavailable = set(hero_cards) | set(public_cards)
    deck = [card for card in FULL_DECK if card not in unavailable]
    world_rng.shuffle(deck)

    cards_needed = 5 - len(public_cards)
    board_tail = deck[:cards_needed]
    cursor = cards_needed
    full_board = public_cards + board_tail

    hero_score = best_hand_score(hero_cards + full_board)
    opponent_scores = []
    for _ in range(num_players - 1):
        opponent_cards = deck[cursor:cursor + 2]
        cursor += 2
        opponent_scores.append(best_hand_score(opponent_cards + full_board))

    best_score = hero_score
    winners = 1
    hero_wins = True
    for score in opponent_scores:
        if score > best_score:
            best_score = score
            winners = 1
            hero_wins = False
        elif score == best_score:
            winners += 1
            if score == hero_score:
                hero_wins = True

    if hero_score < best_score:
        return 0.0
    return 1.0 / winners if hero_wins else 0.0


def _normalize_group(entries):
    """Normalize raw equity values within a group to strength in [0, 1].

    Uses min-max scaling so the weakest entry maps to 0.0 and the
    strongest to 1.0.  Entries with zero samples are left at 0.0.
    """
    equities = [entry["equity"] for entry in entries.values() if entry["samples"] > 0]
    if not equities:
        return
    equity_min = min(equities)
    equity_max = max(equities)
    scale = max(equity_max - equity_min, 1e-9)
    for entry in entries.values():
        if entry["samples"] <= 0:
            entry["strength"] = 0.0
            continue
        entry["strength"] = max(0.0, min(1.0, (entry["equity"] - equity_min) / scale))


def build_preflop_chart(seed, samples_per_class, player_counts):
    """Build the preflop equity chart for each player count via Monte Carlo.

    Groups all 1326 two-card combos into canonical buckets (e.g. "AKs",
    "AKo", "AA") and estimates average equity for each bucket by simulating
    random complete boards against random opponent hands.

    Returns a dict keyed by str(num_players), each containing a "values"
    sub-dict mapping bucket key → {"samples", "equity", "strength"}.
    """
    rng = random.Random(seed)
    chart = {}

    all_combos = []
    for idx, first_card in enumerate(FULL_DECK):
        for second_card in FULL_DECK[idx + 1:]:
            all_combos.append((first_card, second_card))

    buckets = defaultdict(list)
    for combo in all_combos:
        buckets[canonical_preflop_key(combo)].append(combo)

    for num_players in player_counts:
        print(f"  preflop: {num_players} players — {len(buckets)} buckets × {samples_per_class} samples ...")
        entries = {
            key: {"samples": 0, "equity_sum": 0.0}
            for key in sorted(buckets.keys())
        }
        for key, combos in buckets.items():
            for _ in range(samples_per_class):
                hero_cards = rng.choice(combos)
                equity = sample_equity(rng, hero_cards, [], num_players)
                entries[key]["samples"] += 1
                entries[key]["equity_sum"] += equity

        for entry in entries.values():
            entry["equity"] = entry["equity_sum"] / max(entry["samples"], 1)
            del entry["equity_sum"]
        _normalize_group(entries)
        chart[str(num_players)] = {"values": entries}
    return chart


def build_postflop_chart(seed, samples_per_stage, player_counts):
    """Build the postflop equity chart for each player count and street.

    Draws random (hand, board) pairs and accumulates equity per feature key.
    Also builds four levels of coarser fallback keys (by dropping feature
    components from the right of the key string) so that lookups on rare
    feature combinations can fall back to aggregate estimates.  Fallback
    entries are only inserted when no more-specific key already exists
    (setdefault semantics).

    Returns a dict keyed by str(num_players) → stage_name → "values" →
    key → {"samples", "equity", "strength"}.
    """
    rng = random.Random(seed)
    chart = {}

    for num_players in player_counts:
        per_player_chart = {}
        for stage_name, public_count in STAGE_CARD_COUNTS.items():
            print(f"  postflop: {num_players} players, {stage_name} — {samples_per_stage} samples ...")
            entries = {}
            for _ in range(samples_per_stage):
                sampled_cards = rng.sample(FULL_DECK, 2 + public_count)
                hero_cards = sampled_cards[:2]
                public_cards = sampled_cards[2:]
                _, keys = postflop_feature_keys(hero_cards, public_cards)
                feature_key = keys[0]   # most-specific key
                if feature_key not in entries:
                    entries[feature_key] = {"samples": 0, "equity_sum": 0.0}
                equity = sample_equity(rng, hero_cards, public_cards, num_players)
                entries[feature_key]["samples"] += 1
                entries[feature_key]["equity_sum"] += equity

            # Aggregate into four progressively coarser fallback keys.
            fallback_accumulators = [defaultdict(lambda: {"samples": 0, "equity_sum": 0.0}) for _ in range(1, 5)]
            for key, entry in entries.items():
                equity = entry["equity_sum"] / max(entry["samples"], 1)
                entry["equity"] = equity
                del entry["equity_sum"]
                parts = key.split("|")
                fallback_keys = [
                    "|".join(parts[:-2]),           # drop hole_usage + board_paired
                    "|".join(parts[:4]),            # stage|category|made_bin|flush_draw
                    "|".join(parts[:2] + parts[2:3]),  # stage|category|made_bin
                    "|".join(parts[:2]),            # stage|category
                ]
                for level, fallback_key in enumerate(fallback_keys):
                    fallback_accumulators[level][fallback_key]["samples"] += entry["samples"]
                    fallback_accumulators[level][fallback_key]["equity_sum"] += equity * entry["samples"]

            _normalize_group(entries)
            values = dict(entries)
            for accumulator in fallback_accumulators:
                fallback_entries = {}
                for key, value in accumulator.items():
                    fallback_entries[key] = {
                        "samples": value["samples"],
                        "equity": value["equity_sum"] / max(value["samples"], 1),
                    }
                _normalize_group(fallback_entries)
                for key, value in fallback_entries.items():
                    values.setdefault(key, value)  # never overwrite a specific entry
            per_player_chart[stage_name] = {"values": values}
        chart[str(num_players)] = per_player_chart
    return chart


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate offline Monte Carlo strength charts for Texas Hold'em. "
            "Default values come from the CONFIG block at the top of this script."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--seed", type=int, default=SEED,
        help="RNG seed for reproducibility",
    )
    parser.add_argument(
        "--player-counts", type=str, default=None,
        metavar="N,N,...",
        help=f"Comma-separated player counts to generate, e.g. '2,6' (default: {PLAYER_COUNTS})",
    )
    parser.add_argument(
        "--preflop-samples-per-class", type=int, default=PREFLOP_SAMPLES_PER_CLASS,
        help="Monte Carlo rollouts per canonical preflop bucket",
    )
    parser.add_argument(
        "--postflop-samples-per-stage", type=int, default=POSTFLOP_SAMPLES_PER_STAGE,
        help="Random (hand, board) draws per postflop stage × player-count cell",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_PATH,
        help="Destination JSON file",
    )
    args = parser.parse_args()

    player_counts = PLAYER_COUNTS
    if args.player_counts is not None:
        player_counts = [int(n.strip()) for n in args.player_counts.split(",")]

    print("Generating strength chart with settings:")
    print(f"  seed                      = {args.seed}")
    print(f"  player_counts             = {player_counts}")
    print(f"  preflop_samples_per_class = {args.preflop_samples_per_class}")
    print(f"  postflop_samples_per_stage= {args.postflop_samples_per_stage}")
    print(f"  output                    = {args.output}")
    print()

    print("Building preflop chart ...")
    preflop = build_preflop_chart(
        seed=args.seed,
        samples_per_class=args.preflop_samples_per_class,
        player_counts=player_counts,
    )

    print("\nBuilding postflop chart ...")
    postflop = build_postflop_chart(
        seed=args.seed + 1,    # offset so preflop and postflop RNG streams are independent
        samples_per_stage=args.postflop_samples_per_stage,
        player_counts=player_counts,
    )

    chart = {
        "metadata": {
            "description": "Offline Monte Carlo strength chart used for deterministic training/eval lookups.",
            "seed": args.seed,
            "player_counts": player_counts,
            "preflop_samples_per_class": args.preflop_samples_per_class,
            "postflop_samples_per_stage": args.postflop_samples_per_stage,
        },
        "preflop": preflop,
        "postflop": postflop,
    }

    args.output.write_text(json.dumps(chart, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nWrote strength chart to {args.output}")


if __name__ == "__main__":
    main()
