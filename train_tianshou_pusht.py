"""
Run offline RL for the push T example using the CQL algorithm from Tianshou.

Please see the README instructions on how to set up Tianshou before using this script.
"""

import click
import os
import pathlib
import pprint
import yaml
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch
import wandb
from torch.utils.tensorboard import SummaryWriter

from tianshou.data import Collector, CollectStats, ReplayBuffer
from tianshou.trainer import OfflineTrainer
from tianshou.utils import TensorboardLogger, WandbLogger
from tianshou.utils.space_info import SpaceInfo

from rl_helpers.env_helpers import convert_demos_to_dataset, load_dp_policy
from rl_helpers.tianshou_helpers import create_cql_policy


# Set the RL training configuration.
rl_config = {
    # Number of demos to be used for training.
    "num_demos": 25,
    # Discrete vs. continuous action space.
    "use_discrete_actions": False,
    # Model parameters.
    "net_arch_critic": [256, 256],  # default: [256, 256]
    "net_arch_actor": [256, 256],  # default: [256, 256]
    # Learning parameters.
    "total_epochs": 10,  # default: 200
    "batch_size": 256,  # default: 256
    "gradient_steps": 1000,  # default: 5000
    "learning_rate_actor": 1e-4,  # default: 1e-4
    "learning_rate_critic": 3e-4,  # default: 3e-4
    "tau": 0.005,  # default: 0.005
    "gamma": 0.99,  # default: 0.99
    "temperature": 1.0,  # default: 1.0
    # CQL-specific parameters.
    "autotune_alpha": False,  # default: True
    "manual_alpha": 5.0,  # default: 0.2
    "learning_rate_alpha": 1e-4,  # default: 1e-4
    "cql_alpha_lr": 3e-4,  # default: 3e-4
    "cql_weight": 1.0,  # default: 1.0
    "with_lagrange": True,  # default: True
    "lagrange_threshold": 10.0,  # default: 10.0
    "calibrated": True,  # default: True
    # Environment settings.
    "random_seed": 0,
    "residual_observation": "encoding",  # "encoding", "pose"
    "residual_action_mag": 16,
    "max_episode_steps": 200,
    # Reward settings.
    "reward_type": "keypoints",  # "keypoints", "coverage"
    "reward_scale": 1.0,
    "success_bonus": 1,
    "success_termination": False,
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
task_config = {
    "robot_init_x_range": [399, 400],  # default [50, 450]
    "robot_init_y_range": [199, 200],  # default [50, 450]
    "object_init_x_range": [349, 350],  # default [100, 400]
    "object_init_y_range": [349, 350],  # default [100, 400]
    "object_init_angle_default": np.pi / 6,  # default 0
    "object_init_angle_range": 1e-3,  # default np.pi
    "goal_pose": [256, 256, np.pi / 4],  # x, y, theta
}
rl_config["task_config"] = task_config


def train_cql_residual_policy(
    checkpoint, demo_path, output_dir, wandb_activate, device
):
    # Make sure a demo path is provided.
    assert (
        demo_path is not None
    ), "A demo path must be provided if the replay buffer is to be preloaded."

    # Set up the output directory.
    if output_dir:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Set up the logging.
    if wandb_activate:
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        logger = WandbLogger(
            save_interval=1,
            name="pusht_offline_residual_" + timestamp,
            project="LBM_RL",
        )
        run_id = logger.wandb_run.id
        log_path = output_dir + f"/logs/{run_id}"
        pathlib.Path(log_path).mkdir(parents=True, exist_ok=True)
        logger.load(SummaryWriter(log_path))
    else:
        run = wandb.init(mode="disabled")
        run_id = run.id
        log_path = output_dir + f"/logs/{run_id}"
        pathlib.Path(log_path).mkdir(parents=True, exist_ok=True)
        logger = TensorboardLogger(SummaryWriter(log_path))

    # Set up the best model saver.
    model_path = output_dir + f"/models/{run_id}"
    pathlib.Path(model_path).mkdir(parents=True, exist_ok=True)

    def save_best_fn(policy) -> None:
        torch.save(policy.state_dict(), os.path.join(model_path, "best_policy.pth"))

    # Save the configuration.
    pathlib.Path(output_dir + f"/configs/{run_id}").mkdir(parents=True, exist_ok=True)
    with open(output_dir + f"/configs/{run_id}/config.yaml", "w") as file:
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

    # Convert the demos to a dataset.
    dataset = convert_demos_to_dataset(env=env, rl_config=rl_config)
    # Create a replay buffer from the prior data.
    print("Creating the replay buffer...")
    replay_buffer = ReplayBuffer.from_data(
        obs=dataset["obs"],
        act=dataset["act"],
        rew=dataset["rew"],
        done=dataset["done"],
        obs_next=dataset["next_obs"],
        terminated=dataset["done"],
        truncated=np.zeros(dataset["done"].shape),
    )
    print(f"Replay buffer size: {len(replay_buffer)}")

    # Create the CQL policy.
    policy = create_cql_policy(
        rl_config=rl_config,
        space_info=SpaceInfo.from_env(env),
        action_space=env.action_space,
        training=True,
        device=device,
    )

    # Evaluation.
    eval_env = gym.make(
        "PushTImageResidual-v0",
        # Keep the reward scale and the success bonus fixed to facilitate comparisons.
        reward_scale=1.0,
        success_bonus=1.0,
        use_discrete_actions=rl_config["use_discrete_actions"],
    )
    test_collector = Collector[CollectStats](policy, eval_env)

    # Set the seeds.
    eval_env.reset(seed=rl_config["random_seed"])
    np.random.seed(rl_config["random_seed"])
    torch.manual_seed(rl_config["random_seed"])

    # Run the training.
    result = OfflineTrainer(
        policy=policy,
        buffer=replay_buffer,
        test_collector=test_collector,
        max_epoch=rl_config["total_epochs"],
        step_per_epoch=rl_config["gradient_steps"],
        episode_per_test=rl_config["num_eval_episodes"],
        batch_size=rl_config["batch_size"],
        save_best_fn=save_best_fn,
        logger=logger,
    ).run()
    # Report the results.
    pprint.pprint(result)


@click.command()
@click.option("-c", "--checkpoint", required=True)
@click.option("-p", "--demo_path", required=False)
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
