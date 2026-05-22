"""Entry point for PPO self-play league training on PettingZoo Texas Hold'em.

Loads a YAML config file, constructs the hero PPOAgent, OpponentPool, and
SelfPlayRunner, then runs a staged training loop:
  - Each stage specifies num_iterations, opponent_mix, and optionally eval_suites.
  - After each iteration, the hero's policy is updated via PPO on the collected batch.
  - Periodic snapshots are added to the opponent pool for league-style self-play.
  - The best checkpoint (by smoothed eval score) is saved separately from periodic ones.

Artifacts written at the end of training:
  hero_final.pt, best_hero.pt, training_metrics.csv/png, evaluation_metrics.csv/png,
  training_summary.json, latest_game_histories/*.json/.txt
"""

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from agents import PPOAgent
from environments import SelfPlayRunner, detect_env_specs
from evaluation import summarize_eval_history
from networks import PolicyNet, ValueNet
from population import OpponentPool
from showdown_profile import showdown_feature_dim
from utils import (
    plot_evaluation_metrics,
    plot_training_metrics,
    write_episode_trace_json,
    write_episode_trace_text,
    write_evaluation_metrics_csv,
    write_summary_json,
    write_training_metrics_csv,
)


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent


def load_config(config_path):
    """Load a YAML config file and return it as a nested dict."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed):
    """Set random seeds for Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(cfg, override=None):
    """Return the compute device string ("cuda" or "cpu") from config or override."""
    requested = override or cfg["system"].get("device", "auto")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def resolve_output_dir(path_str):
    """Resolve output directory path; relative paths are anchored to the project root."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (PROJECT_DIR / path).resolve()


def build_network_kwargs(cfg):
    """Extract network architecture kwargs (hidden_layers, use_layer_norm) from config."""
    return {
        "hidden_layers": cfg["model"].get("hidden_layers", [128, 128]),
        "use_layer_norm": cfg["model"].get("use_layer_norm", True),
    }


def create_hero_agent(cfg, obs_dim, action_dim, device):
    """Instantiate the PPO hero agent from config, using the resolved obs/action dims."""
    network_kwargs = build_network_kwargs(cfg)
    ppo_cfg = cfg["ppo"]
    policy_net = PolicyNet(input_dim=obs_dim, output_dim=action_dim, **network_kwargs)
    value_net = ValueNet(input_dim=obs_dim, **network_kwargs)
    return PPOAgent(
        policy_net=policy_net,
        value_net=value_net,
        lr=ppo_cfg["lr"],
        gamma=ppo_cfg["gamma"],
        device=device,
        clip_param=ppo_cfg["clip_param"],
        policy_epochs=ppo_cfg["policy_epochs"],
        value_epochs=ppo_cfg["value_epochs"],
        mini_batch_size=ppo_cfg["mini_batch_size"],
        gae_lambda=ppo_cfg["gae_lambda"],
        entropy_coef=ppo_cfg["entropy_coef"],
        reward_scale=ppo_cfg.get("reward_scale", 100.0),
        value_loss=ppo_cfg.get("value_loss", "huber"),
    )


def save_agent_checkpoint(hero_agent, output_path, metadata):
    """Save the hero agent's policy and value state dicts plus metadata to a .pt file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_state_dict": hero_agent.policy.state_dict(),
            "value_state_dict": hero_agent.value.state_dict(),
            "metadata": metadata,
        },
        output_path,
    )


def save_config_snapshot(cfg, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)


def format_train_log(global_iteration, total_iterations, row):
    return (
        f"[iter {global_iteration:03d}/{total_iterations:03d}] "
        f"stage={row['stage']} "
        f"mean_return={row['mean_return']:+.4f} "
        f"bb_per_100={row['bb_per_100']:+.2f} "
        f"roi={row['roi']:+.4f} "
        f"episodes={row['episodes']} "
        f"hero_transitions={row['transitions']} "
        f"vpip={row['vpip']:.3f} "
        f"pfr={row['pfr']:.3f} "
        f"showdown_bluff={row['showdown_bluff_rate']:.3f} "
        f"policy_loss={row['policy_loss']:+.4f} "
        f"value_loss={row['value_loss']:.4f} "
        f"entropy={row['entropy']:.4f}"
    )


def format_eval_log(global_iteration, suite_name, metrics):
    return (
        f"  [eval iter {global_iteration:03d}] suite={suite_name} "
        f"mean_return={metrics['mean_return']:+.4f} "
        f"bb_per_100={metrics['bb_per_100']:+.2f} "
        f"roi={metrics['roi']:+.4f} "
        f"vpip={metrics['vpip']:.3f} "
        f"pfr={metrics['pfr']:.3f} "
        f"showdown_bluff={metrics['showdown_bluff_rate']:.3f} "
        f"win_rate={metrics['win_rate']:.3f} "
        f"episodes={metrics['episodes']}"
    )


def aggregate_eval_score(eval_rows, selection_metric, selection_suites=None):
    """Average selection_metric across eval_rows, optionally filtering to specific suites."""
    if not eval_rows:
        return None
    filtered_rows = eval_rows
    if selection_suites:
        selection_suites = set(selection_suites)
        filtered_rows = [row for row in eval_rows if row["suite"] in selection_suites]
    if not filtered_rows:
        return None
    return float(np.mean([row[selection_metric] for row in filtered_rows]))


def smooth_eval_score(score_history, window):
    """Return the trailing mean of the last `window` eval scores (for best-checkpoint selection)."""
    if not score_history:
        return None
    effective_window = max(1, int(window))
    return float(np.mean(score_history[-effective_window:]))


def run_evaluation_suites(runner, stage_cfg, eval_cfg, global_iteration, seed):
    eval_history = []
    latest_traces = {}
    eval_suites = stage_cfg.get("eval_suites", eval_cfg.get("suites", []))
    eval_episodes = stage_cfg.get("eval_episodes", eval_cfg.get("episodes", 512))
    deterministic_hero = eval_cfg.get("deterministic_hero", True)

    for suite in eval_suites:
        suite_name = suite["name"]
        opponent_mix = suite["opponent_mix"]
        suite_seed = seed + (global_iteration * 1000)
        metrics, latest_trace = runner.evaluate(
            num_episodes=eval_episodes,
            opponent_mix=opponent_mix,
            seed=suite_seed,
            deterministic_hero=deterministic_hero,
            capture_last_episode=True,
        )
        eval_row = {
            "iteration": global_iteration,
            "stage": stage_cfg["name"],
            "suite": suite_name,
            "opponent_mix": opponent_mix,
            "mean_return": metrics["mean_return"],
            "mean_abs_return": metrics["mean_abs_return"],
            "bb_per_hand": metrics["bb_per_hand"],
            "bb_per_100": metrics["bb_per_100"],
            "roi": metrics["roi"],
            "win_rate": metrics["win_rate"],
            "positive_return_rate": metrics["positive_return_rate"],
            "mean_actions": metrics["mean_actions"],
            "vpip": metrics["vpip"],
            "pfr": metrics["pfr"],
            "aggression_rate": metrics["aggression_rate"],
            "fold_rate": metrics["fold_rate"],
            "showdown_rate": metrics["showdown_rate"],
            "saw_flop_rate": metrics["saw_flop_rate"],
            "showdown_bluff_rate": metrics["showdown_bluff_rate"],
            "episodes": metrics["episodes"],
            "hero_seat_breakdown": metrics["hero_seat_breakdown"],
            "opponent_source_mix": metrics["opponent_source_mix"],
            "showdown_profile_snapshot": metrics["showdown_profile_snapshot"],
            "pfr_by_strength_bucket": metrics["pfr_by_strength_bucket"],
            "open_strength_buckets": metrics["open_strength_buckets"],
            "continue_vs_3bet_strength_buckets": metrics["continue_vs_3bet_strength_buckets"],
        }
        print(format_eval_log(global_iteration, suite_name, eval_row))
        eval_history.append(eval_row)
        latest_traces[suite_name] = latest_trace
    return eval_history, latest_traces


def train(cfg):
    """Run the full staged self-play PPO training loop from the given config dict.

    Iterates through each stage in cfg["stages"]:
      - Collects episodes via SelfPlayRunner.collect_batch
      - Updates the hero via PPOAgent.update
      - Periodically saves checkpoints, snapshots, and eval metrics
      - Saves best_hero.pt whenever the smoothed eval score improves

    Writes all training artifacts to cfg["save"]["output_dir"] at completion.
    """
    seed = cfg["train"]["seed"]
    set_seed(seed)

    num_players = cfg["env"]["num_players"]
    device = resolve_device(cfg)
    base_obs_dim, action_dim, agent_names = detect_env_specs(num_players=num_players)
    obs_dim = base_obs_dim + showdown_feature_dim(num_players) if cfg.get("showdown_memory", {}).get("hero_observation", True) else base_obs_dim
    total_iterations = sum(stage["num_iterations"] for stage in cfg["stages"])

    print(
        f"Starting shared-hero PPO self-play for texas_holdem_no_limit_v6 "
        f"with num_players={num_players}, obs_dim={obs_dim} (base={base_obs_dim}), action_dim={action_dim}, device={device}"
    )

    output_dir = resolve_output_dir(cfg["save"]["output_dir"])
    save_config_snapshot(cfg, output_dir)

    hero_agent = create_hero_agent(cfg, obs_dim, action_dim, device)
    opponent_pool = OpponentPool(
        obs_dim=obs_dim,
        action_dim=action_dim,
        network_kwargs=build_network_kwargs(cfg),
        device=device,
        snapshot_dir=output_dir / "snapshots",
        max_snapshots=cfg["opponents"].get("max_snapshots", 8),
    )
    runner = SelfPlayRunner(
        num_players=num_players,
        hero_agent=hero_agent,
        opponent_pool=opponent_pool,
        render_mode=cfg["env"].get("render_mode"),
        reward_shaping=cfg.get("reward_shaping", {}),
        showdown_memory=cfg.get("showdown_memory", {}),
    )

    log_every = cfg["train"].get("log_every", 1)
    selection_metric = cfg.get("eval", {}).get("selection_metric", "bb_per_100")
    selection_window = cfg.get("eval", {}).get("selection_window", 3)
    selection_suites = cfg.get("eval", {}).get("selection_suites", [])
    global_iteration = 0
    train_history = []
    eval_history = []
    latest_eval_traces = {}
    eval_score_history = []
    best_eval_score = None
    best_checkpoint_path = None
    best_checkpoint_iteration = None

    try:
        for stage_cfg in cfg["stages"]:
            stage_name = stage_cfg["name"]
            opponent_mix = stage_cfg["opponent_mix"]
            num_iterations = stage_cfg["num_iterations"]
            episodes_per_batch = stage_cfg["episodes_per_batch"]
            min_hero_transitions = stage_cfg.get("min_hero_transitions", 0)
            checkpoint_every = stage_cfg.get("checkpoint_every", cfg["save"].get("checkpoint_every", 0))
            snapshot_every = stage_cfg.get("snapshot_every", cfg["save"].get("snapshot_every", 0))
            eval_every = stage_cfg.get("eval_every", cfg.get("eval", {}).get("eval_every", 0))

            if stage_cfg.get("seed_snapshot_at_stage_start", False):
                opponent_pool.add_snapshot(hero_agent, global_iteration, stage_name=f"{stage_name}_start")

            print(f"Starting stage '{stage_name}' with opponent mix={opponent_mix}")

            for _ in range(num_iterations):
                global_iteration += 1
                batch_seed = seed + (global_iteration * episodes_per_batch)
                batch_tensors, rollout_metrics = runner.collect_batch(
                    num_episodes=episodes_per_batch,
                    opponent_mix=opponent_mix,
                    min_hero_transitions=min_hero_transitions,
                    seed=batch_seed,
                )

                update_metrics = hero_agent.update(batch_tensors)
                train_row = {
                    "iteration": global_iteration,
                    "stage": stage_name,
                    "opponent_mix": opponent_mix,
                    "mean_return": float(rollout_metrics["mean_return"]),
                    "mean_abs_return": float(rollout_metrics["mean_abs_return"]),
                    "bb_per_hand": float(rollout_metrics["bb_per_hand"]),
                    "bb_per_100": float(rollout_metrics["bb_per_100"]),
                    "roi": float(rollout_metrics["roi"]),
                    "win_rate": float(rollout_metrics["win_rate"]),
                    "positive_return_rate": float(rollout_metrics["positive_return_rate"]),
                    "vpip": float(rollout_metrics["vpip"]),
                    "pfr": float(rollout_metrics["pfr"]),
                    "aggression_rate": float(rollout_metrics["aggression_rate"]),
                    "fold_rate": float(rollout_metrics["fold_rate"]),
                    "showdown_rate": float(rollout_metrics["showdown_rate"]),
                    "saw_flop_rate": float(rollout_metrics["saw_flop_rate"]),
                    "showdown_bluff_rate": float(rollout_metrics["showdown_bluff_rate"]),
                    "policy_loss": float(update_metrics["policy_loss"]),
                    "value_loss": float(update_metrics["value_loss"]),
                    "entropy": float(update_metrics["entropy"]),
                    "transitions": int(rollout_metrics["transitions"]),
                    "batch_size": int(update_metrics["batch_size"]),
                    "mean_actions": float(rollout_metrics["mean_actions"]),
                    "episodes": int(rollout_metrics["episodes"]),
                    "hero_seat_breakdown": rollout_metrics["hero_seat_breakdown"],
                    "opponent_source_mix": rollout_metrics["opponent_source_mix"],
                    "showdown_profile_snapshot": rollout_metrics["showdown_profile_snapshot"],
                    "pfr_by_strength_bucket": rollout_metrics["pfr_by_strength_bucket"],
                    "open_strength_buckets": rollout_metrics["open_strength_buckets"],
                    "continue_vs_3bet_strength_buckets": rollout_metrics["continue_vs_3bet_strength_buckets"],
                }
                train_history.append(train_row)

                if (global_iteration % log_every == 0) or (global_iteration == total_iterations):
                    print(format_train_log(global_iteration, total_iterations, train_row))

                should_snapshot = snapshot_every and (
                    (global_iteration % snapshot_every == 0) or (global_iteration == total_iterations)
                )
                should_checkpoint = checkpoint_every and (
                    (global_iteration % checkpoint_every == 0) or (global_iteration == total_iterations)
                )
                should_eval = eval_every and (
                    (global_iteration % eval_every == 0) or (global_iteration == total_iterations)
                )

                if should_checkpoint:
                    checkpoint_path = output_dir / f"hero_iter_{global_iteration:04d}.pt"
                    save_agent_checkpoint(
                        hero_agent,
                        checkpoint_path,
                        metadata={
                            "iteration": global_iteration,
                            "stage": stage_name,
                            "num_players": num_players,
                            "base_obs_dim": base_obs_dim,
                            "obs_dim": obs_dim,
                            "action_dim": action_dim,
                            "agent_names": agent_names,
                        },
                    )

                stage_eval_rows = []
                if should_eval:
                    stage_eval_rows, stage_eval_traces = run_evaluation_suites(
                        runner=runner,
                        stage_cfg=stage_cfg,
                        eval_cfg=cfg.get("eval", {}),
                        global_iteration=global_iteration,
                        seed=seed,
                    )
                    eval_history.extend(stage_eval_rows)
                    latest_eval_traces = stage_eval_traces
                    raw_eval_score = aggregate_eval_score(
                        stage_eval_rows,
                        selection_metric,
                        selection_suites=selection_suites,
                    )
                    if raw_eval_score is not None:
                        eval_score_history.append(raw_eval_score)
                    stage_eval_score = smooth_eval_score(eval_score_history, selection_window)
                    if stage_eval_score is not None and (
                        best_eval_score is None or stage_eval_score > best_eval_score
                    ):
                        best_eval_score = stage_eval_score
                        best_checkpoint_iteration = global_iteration
                        best_checkpoint_path = output_dir / "best_hero.pt"
                        save_agent_checkpoint(
                            hero_agent,
                            best_checkpoint_path,
                            metadata={
                                "iteration": global_iteration,
                                "stage": stage_name,
                                "num_players": num_players,
                                "base_obs_dim": base_obs_dim,
                                "obs_dim": obs_dim,
                                "action_dim": action_dim,
                                "agent_names": agent_names,
                                "selection_metric": selection_metric,
                                "selection_score": best_eval_score,
                                "selection_score_raw": raw_eval_score,
                                "selection_window": selection_window,
                                "selection_suites": selection_suites,
                            },
                        )

                if should_snapshot:
                    snapshot_score = smooth_eval_score(eval_score_history, selection_window)
                    opponent_pool.add_snapshot(
                        hero_agent,
                        global_iteration,
                        stage_name=stage_name,
                        score=snapshot_score,
                    )
    finally:
        runner.close()

    final_path = output_dir / "hero_final.pt"
    save_agent_checkpoint(
        hero_agent,
        final_path,
        metadata={
            "iteration": global_iteration,
            "num_players": num_players,
            "base_obs_dim": base_obs_dim,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "agent_names": agent_names,
        },
    )

    write_training_metrics_csv(train_history, output_dir / "training_metrics.csv")
    plot_training_metrics(train_history, output_dir / "training_metrics.png")
    if eval_history:
        write_evaluation_metrics_csv(eval_history, output_dir / "evaluation_metrics.csv")
        plot_evaluation_metrics(eval_history, output_dir / "evaluation_metrics.png")
        history_dir = output_dir / "latest_game_histories"
        for suite_name, trace in latest_eval_traces.items():
            write_episode_trace_json(trace, history_dir / f"{suite_name}_latest_game.json")
            write_episode_trace_text(trace, history_dir / f"{suite_name}_latest_game.txt")

    summary = {
        "num_players": num_players,
        "base_obs_dim": base_obs_dim,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "iterations": global_iteration,
        "stages": cfg["stages"],
        "final_checkpoint": str(final_path),
        "best_checkpoint": str(best_checkpoint_path) if best_checkpoint_path is not None else None,
        "recommended_checkpoint": str(best_checkpoint_path) if best_checkpoint_path is not None else str(final_path),
        "best_checkpoint_iteration": best_checkpoint_iteration,
        "best_eval_score": best_eval_score,
        "selection_metric": selection_metric,
        "selection_window": selection_window,
        "selection_suites": selection_suites,
        "eval_score_history": eval_score_history,
        "num_snapshots": opponent_pool.num_snapshots(),
        "best_snapshot_score": opponent_pool.best_snapshot_score(),
        "final_train_metrics": train_history[-1] if train_history else {},
        "final_eval_metrics": summarize_eval_history(eval_history),
        "plots": {
            "training_metrics": str(output_dir / "training_metrics.png"),
            "evaluation_metrics": str(output_dir / "evaluation_metrics.png"),
        },
        "latest_game_histories": {
            suite_name: {
                "json": str((output_dir / "latest_game_histories" / f"{suite_name}_latest_game.json")),
                "text": str((output_dir / "latest_game_histories" / f"{suite_name}_latest_game.txt")),
            }
            for suite_name in latest_eval_traces
        },
    }
    write_summary_json(summary, output_dir / "training_summary.json")
    print(f"Saved final hero checkpoint to {final_path}")
    print(f"Saved artifacts to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Shared-hero PPO league training for PettingZoo no-limit Texas Hold'em")
    parser.add_argument(
        "--config",
        default=str(BASE_DIR / "config.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument("--num-players", type=int, help="Override env.num_players")
    parser.add_argument("--device", type=str, help="Override system.device")
    parser.add_argument("--iterations", type=int, help="Override each stage num_iterations")
    parser.add_argument("--episodes-per-batch", type=int, help="Override each stage episodes_per_batch")
    parser.add_argument("--min-hero-transitions", type=int, help="Override each stage min_hero_transitions")
    parser.add_argument("--eval-episodes", type=int, help="Override eval.episodes and each stage eval_episodes")
    return parser.parse_args()


def apply_overrides(cfg, args):
    cfg = copy.deepcopy(cfg)
    if args.num_players is not None:
        cfg["env"]["num_players"] = args.num_players
    if args.device is not None:
        cfg["system"]["device"] = args.device
    if args.iterations is not None:
        for stage_cfg in cfg["stages"]:
            stage_cfg["num_iterations"] = args.iterations
    if args.episodes_per_batch is not None:
        for stage_cfg in cfg["stages"]:
            stage_cfg["episodes_per_batch"] = args.episodes_per_batch
    if args.min_hero_transitions is not None:
        for stage_cfg in cfg["stages"]:
            stage_cfg["min_hero_transitions"] = args.min_hero_transitions
    if args.eval_episodes is not None:
        cfg.setdefault("eval", {})["episodes"] = args.eval_episodes
        for stage_cfg in cfg["stages"]:
            stage_cfg["eval_episodes"] = args.eval_episodes
    return cfg


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args)
    train(cfg)


if __name__ == "__main__":
    main()
