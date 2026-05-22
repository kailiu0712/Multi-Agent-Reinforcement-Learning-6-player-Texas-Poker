"""Proximal Policy Optimization (PPO) agent with clipped surrogate objective."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .base_agent import BaseRLAgent


class PPOAgent(BaseRLAgent):
    """PPO agent with clipped surrogate objective, GAE(λ) advantages, and separate optimizers.

    Policy and value networks are updated for independent numbers of epochs over
    the same collected trajectory.  Illegal actions are masked before computing
    the policy distribution.

    Key hyperparameters:
        clip_param    – ε for the PPO clipping of the probability ratio
        gae_lambda    – λ for Generalized Advantage Estimation (0=TD, 1=MC)
        entropy_coef  – coefficient added to the policy loss to encourage exploration
        reward_scale  – divisor applied to raw rewards before computing returns
        value_loss    – "huber" (smooth L1) or "mse"
    """

    def __init__(
        self,
        policy_net,
        value_net,
        lr=1e-3,
        gamma=0.99,
        device="cpu",
        clip_param=0.2,
        policy_epochs=4,
        value_epochs=4,
        mini_batch_size=128,
        gae_lambda=0.95,
        entropy_coef=0.01,
        reward_scale=100.0,
        value_loss="huber",
    ):
        super().__init__(policy_net, value_net, lr=lr, gamma=gamma, device=device)
        self.clip_epsilon = clip_param
        self.policy_epochs = policy_epochs
        self.value_epochs = value_epochs
        self.mini_batch_size = mini_batch_size
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.reward_scale = reward_scale
        self.value_loss = value_loss

    def _compute_returns_and_advantages(self, rewards, dones, values):
        """Compute GAE(λ) advantages and discounted returns over the trajectory.

        Iterates backwards through time, accumulating the TD-delta–weighted advantage.
        Returns are advantages + bootstrapped values (targets for value regression).
        Advantages are normalized to zero mean and unit variance before being returned.
        """
        rewards = rewards / self.reward_scale
        returns = torch.zeros_like(rewards, device=self.device)
        advantages = torch.zeros_like(rewards, device=self.device)
        gae = torch.tensor(0.0, device=self.device)

        for t in reversed(range(rewards.size(0))):
            next_non_terminal = 1.0 - dones[t]
            next_value = torch.tensor(0.0, device=self.device) if t == rewards.size(0) - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[t] = gae
            returns[t] = gae + values[t]

        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return returns, advantages

    def _value_loss(self, predictions, targets):
        """Compute the configured value regression loss (Huber / MSE)."""
        if self.value_loss == "huber":
            return F.smooth_l1_loss(predictions, targets)
        if self.value_loss == "mse":
            return F.mse_loss(predictions, targets)
        raise ValueError(f"Unsupported value_loss type: {self.value_loss}")

    def update(self, trajectories):
        """Run value_epochs + policy_epochs of mini-batch PPO updates on the collected trajectory.

        Value network is updated first to reduce baseline variance before the policy
        updates use advantage estimates.  Gradients are clipped to max-norm 0.5.

        Returns a dict of averaged losses and the trajectory batch size.
        """
        if trajectories is None or trajectories["states"].size(0) == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "batch_size": 0,
            }

        states = trajectories["states"]
        actions = trajectories["actions"]
        old_log_probs = trajectories["log_probs"]
        rewards = trajectories["rewards"]
        dones = trajectories["dones"]
        masks = trajectories["masks"]

        batch_size = states.size(0)
        indices = np.arange(batch_size)

        with torch.no_grad():
            values = self.value(states).squeeze(-1)
            returns, advantages = self._compute_returns_and_advantages(rewards, dones, values)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        policy_updates = 0
        value_updates = 0

        for _ in range(self.value_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_idx = indices[start:end]

                mb_states = states[mb_idx]
                mb_returns = returns[mb_idx]

                new_values = self.value(mb_states).squeeze(-1)
                value_loss = self._value_loss(new_values, mb_returns)

                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), max_norm=0.5)
                self.value_optimizer.step()

                total_value_loss += float(value_loss.item())
                value_updates += 1

        for _ in range(self.policy_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_idx = indices[start:end]

                mb_states = states[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_log_probs = old_log_probs[mb_idx]
                mb_advantages = advantages[mb_idx]
                mb_masks = masks[mb_idx]

                logits = self.policy(mb_states)
                masked_logits = logits.masked_fill(~mb_masks, torch.finfo(logits.dtype).min)
                dist = Categorical(logits=masked_logits)

                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.policy_optimizer.step()

                total_policy_loss += float(policy_loss.item())
                total_entropy += float(entropy.item())
                policy_updates += 1

        return {
            "policy_loss": total_policy_loss / max(policy_updates, 1),
            "value_loss": total_value_loss / max(value_updates, 1),
            "entropy": total_entropy / max(policy_updates, 1),
            "batch_size": batch_size,
        }
