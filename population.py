"""Opponent pool managing heuristic agents and self-play checkpoint snapshots."""

import copy
import random
from pathlib import Path

import torch

from opponents import CheckpointPolicyAgent, HeuristicAgent


class OpponentPool:
    """Manages the population of opponents available for self-play training.

    Contains two pools:
      - heuristic_agents: fixed-style rule-based agents (always available)
      - snapshot_records: past hero checkpoints saved to disk

    When the pool exceeds max_snapshots, the lowest-scoring snapshots are pruned
    (score ties are broken by iteration number, keeping more recent snapshots).
    Snapshots are lazy-loaded and cached in memory to avoid repeated disk reads.
    """

    def __init__(self, obs_dim, action_dim, network_kwargs, device, snapshot_dir, max_snapshots=8):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.network_kwargs = copy.deepcopy(network_kwargs)
        self.device = device
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.max_snapshots = max_snapshots

        self.heuristic_agents = {
            style: HeuristicAgent(style=style, device=device)
            for style in [
                "random",
                "loose_passive",
                "tight_passive",
                "calling_station",
                "nit_reg",
                "solid_reg",
                "aggressive",
            ]
        }
        self.snapshot_records = []
        self.snapshot_cache = {}

    def add_snapshot(self, hero_agent, iteration, stage_name, score=None):
        """Save a copy of hero's current policy as a new opponent checkpoint."""
        snapshot_name = f"{stage_name}_iter_{iteration:04d}.pt"
        snapshot_path = self.snapshot_dir / snapshot_name
        checkpoint = {
            "policy_state_dict": hero_agent.policy.state_dict(),
            "value_state_dict": hero_agent.value.state_dict(),
            "metadata": {
                "iteration": iteration,
                "stage_name": stage_name,
                "score": score,
            },
        }
        torch.save(checkpoint, snapshot_path)
        self.snapshot_records.append(
            {
                "path": snapshot_path,
                "iteration": iteration,
                "stage_name": stage_name,
                "score": float(score) if score is not None else None,
            }
        )
        self._prune_snapshots()
        return snapshot_path

    @staticmethod
    def _record_sort_key(record):
        score = record["score"] if record["score"] is not None else -1e18
        return (score, record["iteration"])

    def _prune_snapshots(self):
        """Remove the lowest-scoring snapshots until at most max_snapshots remain.

        Unscored snapshots (score=None) are treated as -inf so scored ones are
        always preferred.  Deleted checkpoint files are also removed from disk.
        """
        if len(self.snapshot_records) <= self.max_snapshots:
            return

        kept_records = sorted(self.snapshot_records, key=self._record_sort_key, reverse=True)[: self.max_snapshots]
        kept_paths = {str(record["path"]) for record in kept_records}
        removed_records = [record for record in self.snapshot_records if str(record["path"]) not in kept_paths]
        self.snapshot_records = kept_records

        for record in removed_records:
            record_path = record["path"]
            self.snapshot_cache.pop(str(record_path), None)
            if record_path.exists():
                record_path.unlink()

    def num_snapshots(self):
        return len(self.snapshot_records)

    def best_snapshot_score(self):
        scored = [record["score"] for record in self.snapshot_records if record["score"] is not None]
        return max(scored) if scored else None

    def _load_snapshot_agent(self, checkpoint_path):
        cache_key = str(checkpoint_path)
        if cache_key not in self.snapshot_cache:
            self.snapshot_cache[cache_key] = CheckpointPolicyAgent(
                checkpoint_path=checkpoint_path,
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                network_kwargs=self.network_kwargs,
                device=self.device,
            )
        return self.snapshot_cache[cache_key]

    def _available_mix(self, opponent_mix):
        available = {}
        for name, weight in opponent_mix.items():
            if weight <= 0:
                continue
            if name == "checkpoint":
                if self.snapshot_records:
                    available[name] = float(weight)
            elif name in self.heuristic_agents or name == "latest":
                available[name] = float(weight)
            else:
                raise ValueError(f"Unsupported opponent source: {name}")
        if not available:
            available["random"] = 1.0
        return available

    def sample_opponent(self, opponent_mix, hero_agent):
        """Sample one opponent agent according to opponent_mix weights.

        opponent_mix is a dict of {source_name: weight} where recognized sources are:
          "random", "loose_passive", "tight_passive", "calling_station",
          "nit_reg", "solid_reg", "aggressive" (heuristic styles),
          "latest"  – current hero agent (self-play),
          "checkpoint" – past hero snapshot (weighted toward higher-scoring ones).

        Returns (agent, source_name).
        """
        available = self._available_mix(opponent_mix)
        names = list(available.keys())
        weights = [available[name] for name in names]
        source = random.choices(names, weights=weights, k=1)[0]

        if source == "latest":
            return hero_agent, "latest"
        if source == "checkpoint":
            ranked_records = sorted(self.snapshot_records, key=self._record_sort_key, reverse=True)
            weights = [max(1.0, len(ranked_records) - idx) for idx in range(len(ranked_records))]
            chosen_record = random.choices(ranked_records, weights=weights, k=1)[0]
            return self._load_snapshot_agent(chosen_record["path"]), "checkpoint"
        return self.heuristic_agents[source], source
