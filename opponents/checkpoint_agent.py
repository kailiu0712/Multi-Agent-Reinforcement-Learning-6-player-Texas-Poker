"""Read-only policy agent loaded from a previously saved training checkpoint."""

import torch
from torch.distributions import Categorical

from networks import PolicyNet


class CheckpointPolicyAgent:
    """Policy agent that replays a frozen snapshot of the hero network as an opponent.

    The policy is loaded in eval mode and never updated, making this safe to use
    concurrently with an ongoing training run (parameters are detached).
    Supports both the standard checkpoint format {"policy_state_dict": ...} and
    a legacy nested format {"hero": {"policy_state_dict": ...}}.
    """

    def __init__(self, checkpoint_path, obs_dim, action_dim, network_kwargs, device="cpu"):
        self.device = torch.device(device)
        self.policy = PolicyNet(
            input_dim=obs_dim,
            output_dim=action_dim,
            **network_kwargs,
        ).to(self.device)
        self.policy.eval()
        self._load(checkpoint_path)

    def _load(self, checkpoint_path):
        """Load policy weights from a .pt checkpoint file."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if "policy_state_dict" in checkpoint:
            state_dict = checkpoint["policy_state_dict"]
        elif "hero" in checkpoint and "policy_state_dict" in checkpoint["hero"]:
            state_dict = checkpoint["hero"]["policy_state_dict"]
        else:
            raise ValueError(f"Unsupported checkpoint format for {checkpoint_path}")
        self.policy.load_state_dict(state_dict)

    @torch.no_grad()
    def get_action(self, obs, mask, deterministic=False, **kwargs):
        """Sample or greedily select an action from the frozen policy."""
        del kwargs
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)

        logits = self.policy(obs)
        masked_logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        dist = Categorical(logits=masked_logits)

        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()
        return action.detach(), dist.log_prob(action).detach()
