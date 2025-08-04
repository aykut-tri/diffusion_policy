"""
Run offline training for the push T task using the d3rlpy library.

Please use this script using the standard dprl virtual environment.
"""

import click
import pathlib
import yaml

import gymnasium as gym
import numpy as np

import d3rlpy
from d3rlpy.algos import AWACConfig, CQLConfig, CRRConfig, IQLConfig
from d3rlpy.dataset import MDPDataset
from d3rlpy.envs import seed_env
from d3rlpy.metrics import EnvironmentEvaluator
from d3rlpy.models import VectorEncoderFactory

from rl_helpers.d3rlpy_helpers import CustomLoggerAdapterFactory
from rl_helpers.env_helpers import convert_demos_to_dataset, load_dp_policy


# Set the RL training configuration.
# NOTE(aykut): In terms of model parameters, the default configuration is used (by not
# passing any arguments) for all the algorithms except for CQL. For CQL, we specify a
# custom alpha and conservative weight following the PTR paper below and the default
# values in the tianshou library: https://arxiv.org/pdf/2210.05178.
rl_config = {
    # The algorithm to be used.
    "algorithm": "cql",  # "cql", "iql", "crr", "awac"
    # Number of demos to be used for training.
    "num_demos": 25,
    # Discrete vs. continuous action space.
    "use_discrete_actions": False,
    # Training configuration.
    "num_epochs": 50,  # default: None
    "steps_per_epoch": 1000,  # default: 10000
    # Actor-critic parameters.
    "net_arch_critic": [256, 256],  # default: [256, 256]
    "net_arch_actor": [256, 256],  # default: [256, 256]
    "use_layer_norm": True,  # default: False
    # CQL-specific parameters.
    "alpha": 5.0,  # default: 1.0, 5.0 in the PTR paper
    "learning_rate_alpha": 1e-4,  # default: 1e-4
    "cql_weight": 1.0,  # default: 5.0, 1.0 in the tianshou library
    # Environment settings.
    "random_seed": 0,
    "residual_observation": "encoding",  # "encoding", "pose"
    "residual_action_mag": 16,
    "max_episode_steps": 500,
    # Reward settings.
    "reward_type": "keypoints",  # "keypoints", "coverage"
    "reward_scale": 1.0,
    "success_bonus": 1,
    "success_termination": True,
    # The number of episodes for evaluation.
    "num_eval_episodes": 10,
}
# Set the optimal transport configuration (for prior data extraction).
ot_config = {
    "demo_indices": list(range(rl_config["num_demos"])),
    "demo_key": "observation",
    "obs_indices": list(range(2, 66)),
}
rl_config["ot_config"] = ot_config
# Set the task configuration.
# NOTE: In offline RL, the initial conditions do not affect the training (whereas the
# goal condition affects the reward). The initial conditions are used only for the
# evaluation.
task_config = {
    "robot_init_x_range": [50, 450],  # default [50, 450]
    "robot_init_y_range": [50, 450],  # default [50, 450]
    "object_init_x_range": [100, 400],  # default [100, 400]
    "object_init_y_range": [100, 400],  # default [100, 400]
    "object_init_angle_default": 0,  # default 0
    "object_init_angle_range": np.pi,  # default np.pi
    "goal_pose": [256, 256, np.pi / 4],  # x, y, theta
}
rl_config["task_config"] = task_config
# Supported d3rlpy algorithms.
policy_models = {
    "awac": AWACConfig,
    "cql": CQLConfig,
    "crr": CRRConfig,
    "iql": IQLConfig,
}


def train_cql_residual_policy(
    checkpoint, demo_path, output_dir, wandb_activate, device
):
    # Set up the output directory.
    if output_dir:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    # Set up the logging.
    logger_adapter_factory = CustomLoggerAdapterFactory(
        output_dir=output_dir,
        wandb_activate=wandb_activate,
        project="LBM_RL",
    )
    # Save the configuration.
    with open(logger_adapter_factory.config_path + "/config.yaml", "w") as file:
        yaml.dump(rl_config, file)

    # Load the checkpoint.
    print("Loading the base policy...")
    policy, cfg = load_dp_policy(checkpoint, device)
    # Register the push T residual environment and create one.
    gym.envs.registration.register(
        id="PushTImageResidual-v0",
        entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
        max_episode_steps=None,
        kwargs={
            "config": cfg,
            "base_policy": policy,
            "reward_type": rl_config["reward_type"],
            "reward_scale": rl_config["reward_scale"],
            "episode_length": rl_config["max_episode_steps"],
            "goal_pose": rl_config["task_config"]["goal_pose"],
            "robot_init_x_range": rl_config["task_config"]["robot_init_x_range"],
            "robot_init_y_range": rl_config["task_config"]["robot_init_y_range"],
            "object_init_x_range": rl_config["task_config"]["object_init_x_range"],
            "object_init_y_range": rl_config["task_config"]["object_init_y_range"],
            "object_init_angle_default": rl_config["task_config"][
                "object_init_angle_default"
            ],
            "object_init_angle_range": rl_config["task_config"][
                "object_init_angle_range"
            ],
            "residual_action_mag": rl_config["residual_action_mag"],
            "residual_observation": rl_config["residual_observation"],
            "success_bonus": rl_config["success_bonus"],
            "success_termination": rl_config["success_termination"],
            "use_discrete_actions": rl_config["use_discrete_actions"],
        },
    )
    env = gym.make(
        "PushTImageResidual-v0",
        demo_path=demo_path,
        num_demos=rl_config["num_demos"],
        ot_config=rl_config["ot_config"],
    )

    # Set the seeds.
    d3rlpy.seed(rl_config["random_seed"])
    seed_env(env, rl_config["random_seed"])

    # Set up the evaluators.
    evaluators = {
        "environment": EnvironmentEvaluator(
            env=env, n_trials=rl_config["num_eval_episodes"]
        )
    }

    # Convert the demos to a dataset.
    dataset = convert_demos_to_dataset(env=env, rl_config=rl_config)
    # Create a replay buffer from the dataset.
    replay_buffer = MDPDataset(
        observations=dataset["obs"],
        actions=dataset["act"],
        rewards=dataset["rew"],
        terminals=dataset["done"],
        timeouts=np.zeros(dataset["done"].shape),
    )
    print(f"The number of transitions in the buffer: {replay_buffer.transition_count}")

    # Create the actor and critic network factories.
    actor_factory = VectorEncoderFactory(
        hidden_units=rl_config["net_arch_actor"],
        use_layer_norm=rl_config["use_layer_norm"],
    )
    critic_factory = VectorEncoderFactory(
        hidden_units=rl_config["net_arch_critic"],
        use_layer_norm=rl_config["use_layer_norm"],
    )
    # Set up the common model configuration.
    model_args = {
        # Actor-critic params.
        "actor_encoder_factory": actor_factory,
        "critic_encoder_factory": critic_factory,
    }
    # Customize the default configuration only for CQL.
    if rl_config["algorithm"] == "cql":
        model_args.update(
            {
                # CQL-specific params.
                "initial_alpha": rl_config["alpha"],
                "alpha_learning_rate": rl_config["learning_rate_alpha"],
                "conservative_weight": rl_config["cql_weight"],
            }
        )
    # Create the policy.
    model_cls = policy_models[rl_config["algorithm"]]
    model = model_cls(**model_args).create(device=device)
    # Run the training.
    model.fit(
        dataset=replay_buffer,
        n_steps=int(rl_config["num_epochs"] * rl_config["steps_per_epoch"]),
        n_steps_per_epoch=rl_config["steps_per_epoch"],
        evaluators=evaluators,
        logger_adapter=logger_adapter_factory,
    )


@click.command()
@click.option("-c", "--checkpoint", required=True)
@click.option("-p", "--demo_path", required=True)
@click.option("-o", "--output_dir", required=False)
@click.option("-w", "--wandb_activate", is_flag=True, default=False)
@click.option("-d", "--device", default="cuda:0")
def main(
    checkpoint,
    demo_path,
    output_dir,
    wandb_activate,
    device,
):
    train_cql_residual_policy(
        checkpoint,
        demo_path,
        output_dir,
        wandb_activate,
        device,
    )
    print("done :)")


if __name__ == "__main__":
    main()
