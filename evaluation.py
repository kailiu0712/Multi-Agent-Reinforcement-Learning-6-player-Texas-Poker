def summarize_eval_history(eval_history):
    """Collapse a list of eval rows into a dict keyed by suite name.

    When a suite appears multiple times (different iterations), only the last
    row for each suite is retained.  Used to populate the training_summary.json
    final_eval_metrics field.
    """
    summary = {}
    for row in eval_history:
        summary[row["suite"]] = {
            "iteration": row["iteration"],
            "mean_return": row["mean_return"],
            "mean_abs_return": row["mean_abs_return"],
            "bb_per_hand": row["bb_per_hand"],
            "bb_per_100": row["bb_per_100"],
            "roi": row["roi"],
            "win_rate": row["win_rate"],
            "positive_return_rate": row["positive_return_rate"],
            "mean_actions": row["mean_actions"],
            "vpip": row["vpip"],
            "pfr": row["pfr"],
            "aggression_rate": row["aggression_rate"],
            "fold_rate": row["fold_rate"],
            "showdown_rate": row["showdown_rate"],
            "saw_flop_rate": row["saw_flop_rate"],
            "showdown_bluff_rate": row.get("showdown_bluff_rate", 0.0),
            "episodes": row["episodes"],
            "stage": row["stage"],
            "hero_seat_breakdown": row.get("hero_seat_breakdown", {}),
            "opponent_source_mix": row.get("opponent_source_mix", {}),
            "showdown_profile_snapshot": row.get("showdown_profile_snapshot", {}),
            "pfr_by_strength_bucket": row.get("pfr_by_strength_bucket", {}),
            "open_strength_buckets": row.get("open_strength_buckets", {}),
            "continue_vs_3bet_strength_buckets": row.get("continue_vs_3bet_strength_buckets", {}),
        }
    return summary
