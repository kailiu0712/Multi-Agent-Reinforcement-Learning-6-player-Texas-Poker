"""Artifact writing and plotting utilities for the training loop."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")   # non-interactive backend — safe in headless/server environments
import matplotlib.pyplot as plt


TRAIN_METRIC_KEYS = [
    "mean_return",
    "mean_abs_return",
    "bb_per_hand",
    "bb_per_100",
    "roi",
    "win_rate",
    "positive_return_rate",
    "vpip",
    "pfr",
    "aggression_rate",
    "fold_rate",
    "showdown_rate",
    "saw_flop_rate",
    "showdown_bluff_rate",
    "policy_loss",
    "value_loss",
    "entropy",
    "transitions",
    "batch_size",
    "mean_actions",
    "episodes",
]


EVAL_METRIC_KEYS = [
    "mean_return",
    "mean_abs_return",
    "bb_per_hand",
    "bb_per_100",
    "roi",
    "win_rate",
    "positive_return_rate",
    "mean_actions",
    "vpip",
    "pfr",
    "aggression_rate",
    "fold_rate",
    "showdown_rate",
    "saw_flop_rate",
    "showdown_bluff_rate",
    "episodes",
]


def write_training_metrics_csv(history, output_path):
    """Write per-iteration training metrics to a CSV file, creating parent dirs if needed."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "iteration",
        "stage",
        "opponent_mix",
        "hero_seat_breakdown",
        "opponent_source_mix",
        "showdown_profile_snapshot",
        "pfr_by_strength_bucket",
        "open_strength_buckets",
        "continue_vs_3bet_strength_buckets",
    ] + TRAIN_METRIC_KEYS
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(
                {
                    "iteration": row["iteration"],
                    "stage": row["stage"],
                    "opponent_mix": json.dumps(row["opponent_mix"], sort_keys=True),
                    "hero_seat_breakdown": json.dumps(_json_safe(row.get("hero_seat_breakdown", {})), sort_keys=True),
                    "opponent_source_mix": json.dumps(_json_safe(row.get("opponent_source_mix", {})), sort_keys=True),
                    "showdown_profile_snapshot": json.dumps(
                        _json_safe(row.get("showdown_profile_snapshot", {})),
                        sort_keys=True,
                    ),
                    "pfr_by_strength_bucket": json.dumps(
                        _json_safe(row.get("pfr_by_strength_bucket", {})),
                        sort_keys=True,
                    ),
                    "open_strength_buckets": json.dumps(
                        _json_safe(row.get("open_strength_buckets", {})),
                        sort_keys=True,
                    ),
                    "continue_vs_3bet_strength_buckets": json.dumps(
                        _json_safe(row.get("continue_vs_3bet_strength_buckets", {})),
                        sort_keys=True,
                    ),
                    **{key: row[key] for key in TRAIN_METRIC_KEYS},
                }
            )


def write_evaluation_metrics_csv(eval_history, output_path):
    """Write per-iteration evaluation metrics to a CSV file, creating parent dirs if needed."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "iteration",
        "stage",
        "suite",
        "opponent_mix",
        "hero_seat_breakdown",
        "opponent_source_mix",
        "showdown_profile_snapshot",
        "pfr_by_strength_bucket",
        "open_strength_buckets",
        "continue_vs_3bet_strength_buckets",
    ] + EVAL_METRIC_KEYS
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in eval_history:
            writer.writerow(
                {
                    "iteration": row["iteration"],
                    "stage": row["stage"],
                    "suite": row["suite"],
                    "opponent_mix": json.dumps(row["opponent_mix"], sort_keys=True),
                    "hero_seat_breakdown": json.dumps(_json_safe(row.get("hero_seat_breakdown", {})), sort_keys=True),
                    "opponent_source_mix": json.dumps(_json_safe(row.get("opponent_source_mix", {})), sort_keys=True),
                    "showdown_profile_snapshot": json.dumps(
                        _json_safe(row.get("showdown_profile_snapshot", {})),
                        sort_keys=True,
                    ),
                    "pfr_by_strength_bucket": json.dumps(
                        _json_safe(row.get("pfr_by_strength_bucket", {})),
                        sort_keys=True,
                    ),
                    "open_strength_buckets": json.dumps(
                        _json_safe(row.get("open_strength_buckets", {})),
                        sort_keys=True,
                    ),
                    "continue_vs_3bet_strength_buckets": json.dumps(
                        _json_safe(row.get("continue_vs_3bet_strength_buckets", {})),
                        sort_keys=True,
                    ),
                    **{key: row[key] for key in EVAL_METRIC_KEYS},
                }
            )


def write_summary_json(summary, output_path):
    """Write the training summary dict as indented JSON, creating parent dirs if needed."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")


def write_episode_trace_json(trace, output_path):
    """Write a single episode trace dict as indented JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_json_safe(trace), indent=2), encoding="utf-8")


def write_episode_trace_text(trace, output_path):
    """Write a human-readable episode trace to a plain text file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not trace:
        output_path.write_text("No trace available.\n", encoding="utf-8")
        return

    lines = []
    lines.append(f"Seed: {trace.get('seed')}")
    lines.append(f"Hero seat: {trace.get('hero_name')}")
    lines.append(f"Seat sources: {trace.get('seat_sources')}")
    lines.append(f"Hero return: {trace.get('hero_return'):+.3f}")
    lines.append(f"Hero win share: {trace.get('hero_win_share'):.3f}")
    lines.append(f"Hero status: {trace.get('hero_status')}")
    lines.append(f"Final stage: {trace.get('final_stage')}")
    lines.append(f"Public cards: {trace.get('public_cards')}")
    lines.append(f"Winners: {trace.get('winners')}")
    lines.append(f"Final returns: {trace.get('final_returns')}")
    lines.append(f"Showdown profiles before: {trace.get('showdown_profiles_before')}")
    lines.append(f"Showdown profiles after: {trace.get('showdown_profiles_after')}")
    lines.append("")

    for step in trace.get("steps", []):
        prefix = f"step {step['step_index']:02d} | {step['actor']} ({step['actor_source']}) | {step['street']}"
        action_text = f"legal={step['legal_actions']} -> chose={step['chosen_action']}"
        lines.append(f"{prefix} | {action_text} | reward_before={step['reward_before_action']:+.3f}")
        if step.get("is_hero"):
            lines.append(f"  hero_visible_cards={step.get('hero_visible_cards', [])}")
            if "preflop_strength" in step:
                lines.append(
                    f"  preflop_strength={step.get('preflop_strength'):.3f} "
                    f"bucket={step.get('strength_bucket')}"
                )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _json_safe(value):
    """Recursively convert numpy scalars and tuples to JSON-serializable Python types."""
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def plot_training_metrics(history, output_path):
    """Plot mean return, BB/100, VPIP, and PFR over training iterations and save to PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return

    figure, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    axes = axes.ravel()
    metric_specs = [
        ("mean_return", "Mean Return", None),
        ("bb_per_100", "BB / 100", None),
        ("vpip", "VPIP", (0.0, 1.0)),
        ("pfr", "PFR", (0.0, 1.0)),
    ]

    for axis, (metric_key, title, ylim) in zip(axes, metric_specs):
        values = [row[metric_key] for row in history]
        axis.plot([row["iteration"] for row in history], values, linewidth=2.0)
        axis.set_title(title)
        axis.set_xlabel("Iteration")
        axis.set_ylabel(title)
        if ylim is not None:
            axis.set_ylim(*ylim)
        axis.grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def plot_evaluation_metrics(eval_history, output_path):
    """Plot evaluation mean return, BB/100, and win rate per eval suite and save to PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not eval_history:
        return

    figure, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
    axes = axes.ravel()
    suites = sorted({row["suite"] for row in eval_history})

    for suite in suites:
        suite_rows = [row for row in eval_history if row["suite"] == suite]
        iterations = [row["iteration"] for row in suite_rows]
        axes[0].plot(iterations, [row["mean_return"] for row in suite_rows], label=suite)
        axes[1].plot(iterations, [row["bb_per_100"] for row in suite_rows], label=suite)
        axes[2].plot(iterations, [row["win_rate"] for row in suite_rows], label=suite)

    axes[0].set_title("Evaluation Mean Return")
    axes[1].set_title("Evaluation BB / 100")
    axes[2].set_title("Evaluation Win Rate")
    axes[2].set_ylim(0.0, 1.0)

    for axis in axes:
        axis.set_xlabel("Iteration")
        axis.grid(alpha=0.25)
        axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
