"""Base class for actor-critic RL agents with shared action-selection logic."""

import os

import torch
from torch.distributions import Categorical


class BaseRLAgent:
    """Holds policy and value networks, optimizers, and common inference utilities.

    Subclasses must implement `update` to define the specific learning algorithm.
    The value optimizer uses half the policy learning rate, which empirically
    stabilizes training when the two networks are updated at different rates.
    """

    def __init__(self, policy_net, value_net, lr=1e-3, gamma=0.99, device="cpu"):
        self.device = torch.device(device)
        self.gamma = gamma

        self.policy = policy_net.to(self.device)
        self.value = value_net.to(self.device)

        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr * 0.5)

    def _build_dist(self, obs, mask):
        """Build a masked Categorical distribution from the policy network output.

        Illegal actions are masked to -inf so they receive zero probability.
        """
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)

        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)

        if not mask.any(dim=-1).all():
            raise ValueError("Encountered an empty legal-action mask for an active agent.")

        logits = self.policy(obs)
        masked_logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        return Categorical(logits=masked_logits)

    def get_action(self, obs, mask, deterministic=False, **kwargs):
        """Sample (or greedily select) an action and return (action_tensor, log_prob)."""
        del kwargs
        dist = self._build_dist(obs, mask)
        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()
        return action.detach(), dist.log_prob(action).detach()

    def save(self, checkpoint_path):
        """Save policy and value state dicts to a .pt checkpoint file."""
        checkpoint = {
            "policy_state_dict": self.policy.state_dict(),
            "value_state_dict": self.value.state_dict(),
        }
        torch.save(checkpoint, checkpoint_path)

    def load(self, checkpoint_path):
        """Load policy and value weights from a .pt checkpoint file."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.value.load_state_dict(checkpoint["value_state_dict"])

    def update(self, *args, **kwargs):
        """Run one update step on a collected trajectory batch.  Must be implemented by subclasses."""
        raise NotImplementedError
