"""Hand evaluation and strength estimation for Texas Hold'em.

Provides:
- Card parsing / normalization utilities
- 5-card hand scoring (returns a comparable tuple; higher is better)
- Best-hand selection from 7 cards (2 hole + up to 5 public)
- Preflop and postflop strength in [0, 1] via precomputed Monte Carlo chart
  (falls back to heuristic when the chart is absent or a key has too few samples)
- Postflop feature encoding (the key scheme used to index the strength chart)
- Big-blind inference from a raw PettingZoo observation

The strength chart is loaded once and cached via lru_cache.
"""

import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


RANK_ORDER = "23456789TJQKA"
SUITS = "SHDC"
FULL_DECK = tuple(f"{suit}{rank}" for suit in SUITS for rank in RANK_ORDER)
CHART_PATH = Path(__file__).with_name("strength_chart.json")
# Postflop chart entries with fewer than this many samples are skipped; the
# lookup falls back to a coarser key to avoid using noisy single-sample values.
POSTFLOP_MIN_SAMPLES = 12


def parse_card(card_code):
    """Parse a 2-character card code into (rank, suit), accepting either character order."""
    token = str(card_code).strip().upper()
    if len(token) != 2:
        raise ValueError(f"Unsupported card code: {card_code}")
    first, second = token[0], token[1]
    if first in SUITS and second in RANK_ORDER:
        return second, first
    if first in RANK_ORDER and second in SUITS:
        return first, second
    raise ValueError(f"Unsupported card code: {card_code}")


def rank_value(rank):
    """Return the numeric rank value: 2 → 2, T → 10, A → 14."""
    return RANK_ORDER.index(rank) + 2


def normalize_card(card_code):
    """Return card in canonical '{suit}{rank}' form, e.g. 'H' + 'A' → 'HA'."""
    rank, suit = parse_card(card_code)
    return f"{suit}{rank}"


def straight_high(ranks):
    """Return the highest card completing a straight from the given rank values, or None.

    Ace is treated as both high (14) and low (1) for wheel straights (A-2-3-4-5).
    """
    unique = sorted(set(ranks))
    if 14 in unique:
        unique = [1] + unique   # allow ace-low wheel
    best = None
    run = 1
    for idx in range(1, len(unique)):
        if unique[idx] == unique[idx - 1] + 1:
            run += 1
            if run >= 5:
                best = unique[idx]
        else:
            run = 1
    return best


def score_five_cards(cards):
    """Score exactly 5 cards and return a comparable tuple (higher tuple = better hand).

    Tuple structure: (hand_rank, *tiebreakers) where hand_rank encodes:
        8=straight flush, 7=quads, 6=full house, 5=flush,
        4=straight, 3=trips, 2=two pair, 1=one pair, 0=high card.
    """
    ranks = sorted((rank_value(parse_card(card)[0]) for card in cards), reverse=True)
    suits = [parse_card(card)[1] for card in cards]
    flush = len(set(suits)) == 1

    rank_counts = {}
    for rank in ranks:
        rank_counts[rank] = rank_counts.get(rank, 0) + 1
    counts = sorted(rank_counts.items(), key=lambda item: (-item[1], -item[0]))
    straight = straight_high(ranks)

    if flush and straight is not None:
        return (8, straight)
    if counts[0][1] == 4:
        kicker = max(rank for rank, count in counts if count == 1)
        return (7, counts[0][0], kicker)
    if counts[0][1] == 3 and counts[1][1] == 2:
        return (6, counts[0][0], counts[1][0])
    if flush:
        return (5, *ranks)
    if straight is not None:
        return (4, straight)
    if counts[0][1] == 3:
        kickers = sorted((rank for rank, count in counts if count == 1), reverse=True)
        return (3, counts[0][0], *kickers)
    if counts[0][1] == 2 and counts[1][1] == 2:
        pair_ranks = sorted((rank for rank, count in counts if count == 2), reverse=True)
        kicker = max(rank for rank, count in counts if count == 1)
        return (2, pair_ranks[0], pair_ranks[1], kicker)
    if counts[0][1] == 2:
        kickers = sorted((rank for rank, count in counts if count == 1), reverse=True)
        return (1, counts[0][0], *kickers)
    return (0, *ranks)


def best_hand_score(cards):
    """Return the best 5-card score tuple from any 5-card subset of the given cards."""
    if len(cards) < 5:
        raise ValueError("Need at least 5 cards to score a postflop hand.")
    return max(score_five_cards(combo) for combo in itertools.combinations(cards, 5))


def best_hand_details(cards):
    """Return (score, combo) for the highest-scoring 5-card subset of the given cards."""
    if len(cards) < 5:
        raise ValueError("Need at least 5 cards to score a postflop hand.")
    best_combo = None
    best_score = None
    for combo in itertools.combinations(cards, 5):
        combo_score = score_five_cards(combo)
        if best_score is None or combo_score > best_score:
            best_score = combo_score
            best_combo = combo
    return best_score, best_combo


def canonical_preflop_key(hand_cards):
    """Return the canonical preflop bucket key for a two-card hand.

    Examples: pocket aces → "AA", ace-king suited → "AKs", ace-king offsuit → "AKo".
    Higher rank is always listed first.
    """
    normalized = [normalize_card(card) for card in hand_cards]
    ranks = sorted((parse_card(card)[0] for card in normalized), key=rank_value, reverse=True)
    suits = [parse_card(card)[1] for card in normalized]
    if ranks[0] == ranks[1]:
        return f"{ranks[0]}{ranks[1]}"
    suited = "s" if suits[0] == suits[1] else "o"
    return f"{ranks[0]}{ranks[1]}{suited}"


def _weighted_rank_fraction(components):
    """Map the tiebreaker rank components of a score tuple to a fraction in [0, 1].

    Uses a positional base-15 weighting so the first (most significant) component
    dominates, mirroring the lexicographic ordering of score tuples.
    """
    if not components:
        return 0.0
    numerator = 0.0
    denominator = 0.0
    for idx, value in enumerate(components, start=1):
        numerator += float(value) / (15.0 ** idx)
        denominator += 14.0 / (15.0 ** idx)
    if denominator <= 0.0:
        return 0.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def _flush_draw(cards, best_category):
    """Return 1 if the hand has a 4-flush draw but not yet a made flush (category ≥ 5)."""
    if best_category >= 5:
        return 0
    suits = [parse_card(card)[1] for card in cards]
    suit_counts = {suit: suits.count(suit) for suit in SUITS}
    return int(max(suit_counts.values()) >= 4)


def _straight_draw(cards, best_category):
    """Return 1 if the hand has a 4-straight draw but not yet a made straight (category ≥ 4)."""
    if best_category >= 4:
        return 0
    ranks = [rank_value(parse_card(card)[0]) for card in cards]
    unique = sorted(set(ranks))
    if 14 in unique:
        unique = [1] + unique
    best_run = 1
    run = 1
    for idx in range(1, len(unique)):
        if unique[idx] == unique[idx - 1] + 1:
            run += 1
            best_run = max(best_run, run)
        else:
            run = 1
    return int(best_run >= 4)


def _board_paired(public_cards):
    """Return 1 if any two public cards share the same rank, else 0."""
    ranks = [parse_card(card)[0] for card in public_cards]
    return int(len(set(ranks)) < len(ranks))


def _hole_usage(best_combo, hand_cards):
    """Return how many hole cards appear in the best 5-card combo (0, 1, or 2)."""
    hand_set = set(normalize_card(card) for card in hand_cards)
    return sum(1 for card in best_combo if normalize_card(card) in hand_set)


def _postflop_stage(public_cards):
    """Return the betting-street name ("flop"/"turn"/"river") from the public card count."""
    stage_size = len(public_cards)
    return {
        3: "flop",
        4: "turn",
        5: "river",
    }.get(stage_size, f"board_{stage_size}")


def postflop_feature_snapshot(hand_cards, public_cards):
    """Return a dict of board-texture features describing the current postflop state.

    Features:
        stage        – betting street ("flop"/"turn"/"river")
        category     – hand-rank category 0–8 (0=high card, 8=straight flush)
        made_bin     – within-category strength bucket 0–3 (0=bottom, 3=top)
        flush_draw   – 1 if holding a 4-flush draw with no made flush
        straight_draw– 1 if holding a 4-straight draw with no made straight
        board_paired – 1 if the board has a paired rank
        hole_usage   – number of hole cards (0–2) that appear in the best combo
    """
    cards = list(hand_cards) + list(public_cards)
    best_score, best_combo = best_hand_details(cards)
    category = int(best_score[0])
    rank_fraction = _weighted_rank_fraction(best_score[1:])
    made_bin = min(3, int(rank_fraction * 4.0))
    return {
        "stage": _postflop_stage(public_cards),
        "category": category,
        "made_bin": made_bin,
        "flush_draw": _flush_draw(cards, category),
        "straight_draw": _straight_draw(cards, category),
        "board_paired": _board_paired(public_cards),
        "hole_usage": _hole_usage(best_combo, hand_cards),
    }


def postflop_feature_keys(hand_cards, public_cards):
    """Return (features_dict, fallback_keys) for a postflop hand, most- to least-specific.

    The first key in fallback_keys is the fully-specified chart key:
        "{stage}|c{category}|b{made_bin}|fd{flush_draw}|sd{straight_draw}|hu{hole_usage}|bp{board_paired}"
    Subsequent keys drop feature components from the right so that chart lookups
    can degrade gracefully when a specific key has too few samples.
    """
    features = postflop_feature_snapshot(hand_cards, public_cards)
    stage = features["stage"]
    category = features["category"]
    made_bin = features["made_bin"]
    flush_draw = features["flush_draw"]
    straight_draw = features["straight_draw"]
    board_paired = features["board_paired"]
    hole_usage = features["hole_usage"]
    specific = (
        f"{stage}|c{category}|b{made_bin}|fd{flush_draw}|sd{straight_draw}|"
        f"hu{hole_usage}|bp{board_paired}"
    )
    fallbacks = [
        specific,
        f"{stage}|c{category}|b{made_bin}|fd{flush_draw}|sd{straight_draw}",
        f"{stage}|c{category}|fd{flush_draw}|sd{straight_draw}",
        f"{stage}|c{category}|b{made_bin}",
        f"{stage}|c{category}",
    ]
    return features, fallbacks


def _heuristic_preflop_strength(hand_cards):
    """Estimate preflop strength in [0, 1] using a hand-crafted formula (no chart required).

    Scores pairs highly (pair rank + bonus), and unpaired hands by high card, low card,
    suitedness, and connectedness.  Used as a fallback when the chart is unavailable.
    """
    ranks = sorted((rank_value(parse_card(card)[0]) for card in hand_cards), reverse=True)
    suits = [parse_card(card)[1] for card in hand_cards]
    pair = ranks[0] == ranks[1]
    suited = suits[0] == suits[1]
    gap = abs(ranks[0] - ranks[1])
    high = max(ranks)
    low = min(ranks)

    score = 0.0
    if pair:
        score += 0.55 + (high / 20.0)
    else:
        score += (high - 2) / 16.0 * 0.35
        score += (low - 2) / 16.0 * 0.15
        if suited:
            score += 0.08
        if gap <= 1:
            score += 0.08
        elif gap == 2:
            score += 0.04
        if high >= 13 and low >= 10:
            score += 0.10
        elif high >= 12 and low >= 8:
            score += 0.05
    return float(np.clip(score, 0.0, 1.0))


def _heuristic_postflop_strength(hand_cards, public_cards):
    """Estimate postflop strength in [0, 1] using hand category and draw bonuses (no chart).

    Used as a fallback when the chart is absent or the key has too few samples.
    """
    cards = list(hand_cards) + list(public_cards)
    best_score = best_hand_score(cards)
    category = best_score[0]
    score = category / 8.0

    ranks = [rank_value(parse_card(card)[0]) for card in cards]
    suits = [parse_card(card)[1] for card in cards]
    suit_counts = {suit: suits.count(suit) for suit in SUITS}
    if max(suit_counts.values()) == 4:
        score += 0.08
    if straight_high(ranks) is None:
        unique = sorted(set(ranks))
        if 14 in unique:
            unique = [1] + unique
        best_run = 1
        run = 1
        for idx in range(1, len(unique)):
            if unique[idx] == unique[idx - 1] + 1:
                run += 1
                best_run = max(best_run, run)
            else:
                run = 1
        if best_run == 4:
            score += 0.06
    return float(np.clip(score, 0.0, 1.0))


def _nearest_chart_player_count(chart_keys, num_players):
    """Return the chart key (as a string) whose player count is closest to num_players."""
    available = sorted(int(key) for key in chart_keys)
    if not available:
        return None
    return str(min(available, key=lambda value: abs(value - int(num_players))))


@lru_cache(maxsize=1)
def _load_strength_chart():
    """Load strength_chart.json once and cache it; return None if the file is missing."""
    if not CHART_PATH.exists():
        return None
    with CHART_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def estimate_preflop_strength(hand_cards, num_players=6):
    """Return preflop hand strength in [0, 1] for the given player count.

    Looks up the canonical bucket key in the precomputed chart; falls back to
    the heuristic formula if the chart is absent or the player count is unmatched.
    """
    chart = _load_strength_chart()
    if chart is not None:
        player_count_key = _nearest_chart_player_count(chart.get("preflop", {}).keys(), num_players)
        if player_count_key is not None:
            key = canonical_preflop_key(hand_cards)
            entry = chart["preflop"][player_count_key]["values"].get(key)
            if entry is not None:
                return float(entry["strength"])
    return _heuristic_preflop_strength(hand_cards)


def estimate_postflop_strength(hand_cards, public_cards, num_players=6):
    """Return postflop hand strength in [0, 1] for the current board state.

    Iterates the fallback key chain (most-specific → stage|category) until an entry
    with ≥ POSTFLOP_MIN_SAMPLES is found.  Falls back to the heuristic formula if
    the chart is missing or no key meets the sample threshold.
    """
    chart = _load_strength_chart()
    if chart is not None:
        player_count_key = _nearest_chart_player_count(chart.get("postflop", {}).keys(), num_players)
        if player_count_key is not None:
            features, fallback_keys = postflop_feature_keys(hand_cards, public_cards)
            stage_chart = chart["postflop"][player_count_key].get(features["stage"], {})
            values = stage_chart.get("values", {})
            for key in fallback_keys:
                entry = values.get(key)
                if entry is not None and int(entry.get("samples", 0)) >= POSTFLOP_MIN_SAMPLES:
                    return float(entry["strength"])
    return _heuristic_postflop_strength(hand_cards, public_cards)


def infer_big_blind(raw_obs):
    """Infer the big blind size from posted chip contributions in the raw observation.

    Takes the second-smallest positive contribution as the big blind (the smallest
    is the small blind).  Returns 2.0 as a safe minimum when contributions are missing.
    """
    positive_contributions = sorted(float(chip) for chip in raw_obs["all_chips"] if chip > 0)
    if len(positive_contributions) >= 2:
        return max(2.0, positive_contributions[1])
    if positive_contributions:
        return max(2.0, positive_contributions[0])
    return 2.0
