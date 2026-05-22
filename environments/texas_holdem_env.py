"""Thin wrappers around the PettingZoo no-limit Texas Hold'em environment."""

from pettingzoo.classic import texas_holdem_no_limit_v6


def make_env(num_players, render_mode=None):
    """Create and return a PettingZoo no-limit Texas Hold'em environment."""
    if num_players < 2 or num_players > 8:
        raise ValueError(f"Expected num_players in [2, 8], got {num_players}")
    return texas_holdem_no_limit_v6.env(num_players=num_players, render_mode=render_mode)


def detect_env_specs(num_players):
    """Probe a fresh environment to return (obs_dim, action_dim, agent_names).

    Resets with seed=0, reads the first observation, then closes the env.
    Used once at startup to determine network input/output sizes.
    """
    env = make_env(num_players=num_players, render_mode=None)
    env.reset(seed=0)
    first_obs, _, _, _, _ = env.last()

    obs_dim = int(first_obs["observation"].shape[0])
    action_dim = int(env.action_space(env.agent_selection).n)
    agent_names = list(env.possible_agents)

    env.close()
    return obs_dim, action_dim, agent_names

