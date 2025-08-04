"""
Helper functions for Tianshou methods.
"""

import torch

from tianshou.policy import CQLPolicy
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ActorProb, Critic


def create_cql_policy(rl_config, space_info, action_space, training, device):
    """
    Create a CQL policy given the RL config and the training mode.
    """
    # Get the relevant environment info.
    state_shape = space_info.observation_info.obs_shape
    action_shape = space_info.action_info.action_shape
    action_dim = space_info.action_info.action_dim
    max_action = space_info.action_info.max_action
    min_action = space_info.action_info.min_action

    # Create the actor.
    net_a = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=rl_config["net_arch_actor"],
        device=device,
    )
    actor = ActorProb(
        net_a,
        action_shape=action_shape,
        device=device,
        unbounded=True,
        conditioned_sigma=True,
    ).to(device)
    actor_optim = torch.optim.Adam(
        actor.parameters(), lr=rl_config["learning_rate_actor"]
    )

    # Create the critics.
    net_c1 = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=rl_config["net_arch_critic"],
        concat=True,
        device=device,
    )
    net_c2 = Net(
        state_shape=state_shape,
        action_shape=action_shape,
        hidden_sizes=rl_config["net_arch_critic"],
        concat=True,
        device=device,
    )
    critic = Critic(net_c1, device=device).to(device)
    critic_optim = torch.optim.Adam(
        critic.parameters(), lr=rl_config["learning_rate_critic"]
    )
    critic2 = Critic(net_c2, device=device).to(device)
    critic2_optim = torch.optim.Adam(
        critic2.parameters(), lr=rl_config["learning_rate_critic"]
    )

    # Set the alpha automatically.
    if rl_config["autotune_alpha"]:
        target_entropy = -action_dim
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha_optim = torch.optim.Adam([log_alpha], lr=rl_config["learning_rate_alpha"])
        alpha = (target_entropy, log_alpha, alpha_optim)
        print(f"\nAuto-tuned alpha: {alpha[0]}\n")
    else:
        alpha = rl_config["manual_alpha"]

    # Initialize the CQL args.
    cql_args = {
        # Actor-critic networks.
        "actor": actor,
        "actor_optim": actor_optim,
        "critic": critic,
        "critic_optim": critic_optim,
        "critic2": critic2,
        "critic2_optim": critic2_optim,
        # Action space.
        "action_space": action_space,
        "min_action": min_action,
        "max_action": max_action,
        # Device.
        "device": device,
    }
    # Add the CQL args relevant to the training.
    if training:
        print("Creating a CQL policy for training.")
        # Set the CQL args for training.
        cql_args.update(
            {
                # General learning params.
                "tau": rl_config["tau"],
                "gamma": rl_config["gamma"],
                "temperature": rl_config["temperature"],
                # CQL-specific params.
                "alpha": alpha,
                "cql_alpha_lr": rl_config["cql_alpha_lr"],
                "cql_weight": rl_config["cql_weight"],
                "with_lagrange": rl_config["with_lagrange"],
                "lagrange_threshold": rl_config["lagrange_threshold"],
                "calibrated": rl_config["calibrated"],
            }
        )

    # Create the policy.
    policy = CQLPolicy(**cql_args)
    # Turn the policy into evaluation mode if not training.
    if not training:
        policy.eval()
        print("Creating a CQL policy for evaluation.")
    # Return the policy.
    return policy
