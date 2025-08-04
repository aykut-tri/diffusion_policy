"""
This script provides methods for the training and evaluation of a
residual policy that complements a diffusion policy for the push-T task.
"""

import pathlib
from datetime import datetime

import click
import yaml
import gymnasium as gym
import numpy as np
import wandb

from stable_baselines3 import DDPG, SAC, TD3, DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv
from wandb.integration.sb3 import WandbCallback

from rl_helpers.env_helpers import load_dp_policy

from rl_helpers.sb3_helpers import (
    VisualizationCallback,
    EvalCallback,
    ModelControlCallback,
)
from stable_baselines3.common.callbacks import CheckpointCallback

# Set the RL training configuration.
rl_config = {
    ### Model parameters.
    "algorithm": "td3",  # sac, ddpg, td3, ppo, dqn, ppo_discrete
    "net_arch_critic": [256, 256],
    ## SAC-, TD3-, DDPG-, and PPO-specific model parameters.
    "net_arch_actor": [256, 256],
    ## SAC-, TD3-, and DDPG-specific model parameters.
    "use_layer_norm": True,  # default in sb3: False
    "with_bias": False,  # default in sb3: True
    "n_critics": 10,  # default in sb3: 2
    "actor_dropout_prob": 0.0,  # default in sb3: None / 0.0
    "pass_actions_to_each_layer": True,  # default in sb3: False
    ### Learning parameters.
    "total_timesteps": 5000,
    "learning_starts": 1000,
    "batch_size": 512,
    "learning_rate": 1e-4,
    "gradient_steps": 2000,
    "buffer_size": 100000,  # NOTE: Please do NOT reduce the buffer size unless you know what you are doing.
    ## SAC-, TD3-, and DDPG-specific learning parameters.
    "sac_noise": False,
    "noise_magnitude": 0.1,
    "anneal_noise": False,
    "anneal_noise_factor": 0.5,  # This is the factor by which the noise magnitude is multiplied.
    "anneal_noise_margin": 0.1,  # Only when the best eval reward is improved by this margin, the noise magnitute will be multipled with the factor.
    ## SAC-, TD3-, and DDPG-specific parameters for RL with prior data.
    "preload_replay_buffer": True,
    "symmetric_batch": True,
    ## (SAC-, TD3-, and DDPG-specific learning parameters.
    "policy_delay": 2,  # default in sb3: 2
    # Policy net control params.
    "zero_last_layer_actor": False,
    "steps_for_actor_freeze": None,  # Steps before the actor is frozen which is intended for warm starting the critic. None to disable the critic warm starting
    ### Environment settings.
    "random_seed": 0,
    "residual_observation": "encoding",  # "encoding", "pose"
    "residual_action_mag": 16,
    "max_episode_steps": 200,
    "num_demos": 2,  # Number of demos to be loaded into the env, also used to preload the replay buffer if exists.
    ## Reward settings.
    "reward_type": "keypoints",  # "keypoints", "coverage", "ot"
    "reward_scale": 1.0,
    "success_bonus": 1,
    "success_termination": False,
    ### Evaluation and logging parameters.
    "eval_freq": 200,  # This should be at least the value of max_episode_steps.
    "num_eval_episodes": 1,
    "checkpoint_every": 200,  # This is step rather than episode.
    "log_interval": 1,
    "eval_demo_number": 2,  # Number of demos to be used for evaluation.
    "eval_demo_indices": [],
}
# Add the optimal transport configuration.
ot_config = {
    "demo_indices": list(range(rl_config["num_demos"])),
    "demo_key": "observation",
    "obs_indices": list(range(2, 66)),
    # How many of the last frames should be used from the target trajectory.
    # If 0, the whole trajectory is used.
    "use_last_nframes": 0,
    # Evaluate the OT reward for all demos and pick the maxima.
    "use_max_of_all_demos": True,
    # Selection criteria for the target demo. These cannot be True at the same time.
    "use_demo_w_closest_init": False,
    "use_demo_w_closest_goal": False,
    # Visualization flag for debugging the OT computation.
    "visualize_demo_trajectories": False,
}
rl_config["ot_config"] = ot_config

task_config = {
    "robot_init_x_range": [399, 400],  # default [50, 450]
    "robot_init_y_range": [199, 200],  # default [50, 450]
    "object_init_x_range": [349, 350],  # default [100, 400]
    "object_init_y_range": [349, 350],  # default [100, 400]
    "object_init_angle_default": np.pi / 2,  # default 0
    "object_init_angle_range": 1e-3,  # default np.pi
    "goal_pose": [256, 256, np.pi / 4],  # x, y, theta
}
rl_config["task_config"] = task_config
# Supported off-policy learning algorithms.
policy_models = {
    # off policy
    "td3": TD3,
    "ddpg": DDPG,
    "sac": SAC,
    "dqn": DQN,  # uses discrete actions
    # on policy
    "ppo": PPO,
}


def train_residual_policy(
    checkpoint,
    demo_path,
    eval_demo_path,
    output_dir,
    wandb_activate,
    device,
):

    # Set up the output directory.
    if output_dir:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Initialize wandb.
    if wandb_activate:
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        run = wandb.init(
            project="LBM_RL",
            name="pusht_residual_" + timestamp,
            sync_tensorboard=True,
            monitor_gym=True,
            save_code=True,
        )
    else:
        run = wandb.init(mode="disabled")

    # Use the wandb configuration if running a sweep.
    if len(wandb.config.items()) != 0:
        global rl_config, ot_config, task_config
        for key, value in wandb.config.items():
            assert (
                key in rl_config.keys()
            ), "Error in sweep parameters, key does not exist."
            rl_config[key] = value

        assert type(rl_config["zero_last_layer_actor"]) == type(True)
        # This is needed because Wandb pases None as a string from the sweep parameters.
        if rl_config["steps_for_actor_freeze"] == "None":
            rl_config["steps_for_actor_freeze"] = None
        if rl_config["steps_for_actor_freeze"] is not None:
            assert isinstance(
                rl_config["steps_for_actor_freeze"], (int, float)
            ), "It must be a number or None."

    # Update the evaluation demo path.
    rl_config["eval_demo_path"] = eval_demo_path

    # Save the configuration.
    pathlib.Path(output_dir + f"/configs/{run.id}").mkdir(parents=True, exist_ok=True)
    with open(output_dir + f"/configs/{run.id}/config.yaml", "w") as file:
        yaml.dump(rl_config, file)

    # Get the off-policy learning algorithm type.
    if rl_config["algorithm"] == "ppo_discrete":
        model_cls = PPO
    else:
        model_cls = policy_models[rl_config["algorithm"]]
    print(f"Using the {rl_config['algorithm']} algorithm.")

    # Confirm that a demo path is provided if buffer preloading is enabled.
    if rl_config["preload_replay_buffer"] and rl_config["algorithm"] in [
        "sac",
        "td3",
        "ddpg",
        "dqn",
    ]:
        assert (
            demo_path is not None
        ), "A demo path must be provided if the replay buffer is to be preloaded."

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
            "symmetric_batch": rl_config["symmetric_batch"],
            "use_discrete_actions": (
                True if rl_config["algorithm"] in ["dqn", "ppo_discrete"] else False
            ),
        },
    )
    env = gym.make(
        "PushTImageResidual-v0",
        demo_path=demo_path,
        num_demos=rl_config["num_demos"],
        ot_config=rl_config["ot_config"],
    )

    # Create an evaluation callback.
    eval_env = gym.make(
        "PushTImageResidual-v0",
        # Keep the reward scale and the success bonus fixed to facilitate comparisons.
        reward_scale=1.0,
        success_bonus=1.0,
        use_discrete_actions=(
            True if rl_config["algorithm"] in ["dqn", "ppo_discrete"] else False
        ),
    )
    eval_env.reset(seed=rl_config["random_seed"])
    eval_env = DummyVecEnv([lambda: Monitor(eval_env, info_keywords=("is_success",))])
    eval_callback = EvalCallback(
        eval_env=eval_env,
        n_eval_episodes=rl_config["num_eval_episodes"],
        best_model_save_path=output_dir + f"/models/{run.id}",
        log_path=output_dir + f"/eval_logs/{run.id}",
        eval_freq=rl_config["eval_freq"],
        deterministic=True,
        render=True,
        eval_random_seed=rl_config["random_seed"],
        anneal_noise=rl_config["anneal_noise"],
        anneal_noise_factor=rl_config["anneal_noise_factor"],
        anneal_noise_margin=rl_config["anneal_noise_margin"],
    )

    # Define the learning model parameters.
    if rl_config["algorithm"] in ["sac", "td3", "ddpg", "dqn"]:

        if rl_config["algorithm"] == "dqn":
            num_actions = env.action_space.n
            net_arch = rl_config["net_arch_critic"]
            policy_kwargs = {"net_arch": net_arch}
        else:
            num_actions = env.action_space.shape[-1]
            net_arch = dict(
                pi=rl_config["net_arch_actor"], qf=rl_config["net_arch_critic"]
            )
            policy_kwargs = {
                "net_arch": net_arch,
                "use_layer_norm": rl_config["use_layer_norm"],
                "with_bias": rl_config["with_bias"],
                "n_critics": rl_config["n_critics"],
                "actor_dropout_prob": rl_config["actor_dropout_prob"],
                "pass_actions_to_each_layer": rl_config["pass_actions_to_each_layer"],
            }
            # Define the action noise.
            action_noise = NormalActionNoise(
                mean=np.zeros(num_actions),
                sigma=rl_config["noise_magnitude"] * np.ones(num_actions),
            )
            if not rl_config["sac_noise"] and rl_config["algorithm"] == "sac":
                action_noise = None

    elif rl_config["algorithm"] in ["ppo", "ppo_discrete"]:
        net_arch = dict(pi=rl_config["net_arch_actor"], vf=rl_config["net_arch_critic"])
        policy_kwargs = {"net_arch": net_arch}

    common_model_args = {
        "policy": "MlpPolicy",
        "policy_kwargs": policy_kwargs,
        "env": env,
        "batch_size": rl_config["batch_size"],
        "learning_rate": rl_config["learning_rate"],
        "verbose": 1,
        "device": device,
        "tensorboard_log": output_dir + f"/runs/{run.id}",
    }

    if rl_config["algorithm"] in ["sac", "td3", "ddpg", "dqn"]:
        off_policy_model_args = {
            "buffer_size": rl_config["buffer_size"],
            "gradient_steps": rl_config["gradient_steps"],
            "learning_starts": rl_config["learning_starts"],
            # NOTE: Please DO NOT CHANGE the following parameters unless you know
            # what you are doing. In particular, the training frequency is set to
            # 1 episode because the reward is modified with optimal transport
            # reward per episode on the sb3 side.
            "train_freq": (1, "episode"),
        }
        model_args = common_model_args | off_policy_model_args
        if rl_config["algorithm"] != "ddpg":
            # Specify the rollout frequency if not using DDPG.
            model_args["stats_window_size"] = 1
        if rl_config["algorithm"] != "dqn":
            model_args["action_noise"] = action_noise
        if rl_config["algorithm"] == "td3":
            model_args["policy_delay"] = rl_config["policy_delay"]
    else:
        model_args = common_model_args

    # Create the model.
    model = model_cls(**model_args)
    model.set_random_seed(rl_config["random_seed"])

    # Instantiate a visualization callback object for customized logging.
    vis_callback = VisualizationCallback(
        output_dir=output_dir,
        run_id=run.id,
        rl_algorithm=rl_config['algorithm'],
        eval_demo_path=rl_config["eval_demo_path"],
        eval_demo_number=rl_config["eval_demo_number"],
        eval_demo_indices=rl_config["eval_demo_indices"],
    )

    # Preload the replay buffer.
    if rl_config["preload_replay_buffer"] and rl_config["algorithm"] in [
        "sac",
        "td3",
        "ddpg",
        "dqn",
    ]:
        buffer_pos = 0
        for ep_no, demo in enumerate(env.demo):
            # Load the rewards.
            if rl_config["reward_type"] == "keypoints":
                rewards = demo["keypoint_reward"]
            elif rl_config["reward_type"] == "coverage":
                rewards = demo["coverage_reward"]
            elif rl_config["reward_type"] == "ot":
                rewards = np.nan * np.ones_like(demo["coverage_reward"])
            else:
                raise NotImplementedError(
                    f"Reward type {rl_config['task_config']['reward_type']} not implemented."
                )
            # Add the episode transitions to the replay buffer.
            for step_no, obs in enumerate(demo["observation"]):
                done = False
                # Check for completion.
                if step_no == len(demo["observation"]) - 1:
                    done = True
                action_key = (
                    "normalized_residual_action"
                    if rl_config["algorithm"] != "dqn"
                    else "discrete_residual_action"
                )
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=(demo["observation"][step_no + 1] if not done else obs),
                    action=demo[action_key][step_no],
                    reward=rewards[step_no],
                    done=done,
                    infos=[{}],
                )
            # Make sure the buffer is not full.
            assert (
                model.replay_buffer.size() < rl_config["buffer_size"]
            ), "The replay buffer is full."
            # Check the episode in the replay buffer.
            assert model.replay_buffer.size() == buffer_pos + len(demo["observation"])
            assert model.replay_buffer.dones[buffer_pos + step_no]
            assert (
                np.sum(model.replay_buffer.dones[buffer_pos : buffer_pos + step_no + 1])
                == 1
            )
            # Update the buffer pos.
            buffer_pos += len(demo["observation"])
            # Inform the user.
            print(f"Added episode {ep_no+1}/{len(env.demo)} to the replay buffer.")

    model_control_callback = ModelControlCallback(
        net_arch_actor=rl_config["net_arch_actor"],
        zero_last_layer_actor=rl_config["zero_last_layer_actor"],
        steps_for_actor_freeze=rl_config["steps_for_actor_freeze"],
    )

    # Using this callback instead of WandbCallback to save all the checkpoints
    # at a given frequency. WandbCallback keeps overriding the model file at every call.
    save_checkpoints_callback = CheckpointCallback(
        save_freq=rl_config["checkpoint_every"],
        save_path=output_dir + f"/models/{run.id}",
        name_prefix="rl_model",
    )

    wandb_callback = WandbCallback(
        verbose=2,
    )
    callbacks = [
        wandb_callback,
        vis_callback,
        eval_callback,
        save_checkpoints_callback,
    ]
    if rl_config["algorithm"] in ["sac", "td3", "ddpg"]:
        callbacks.append(model_control_callback)

    # Train.
    model.learn(
        total_timesteps=rl_config["total_timesteps"],
        log_interval=rl_config["log_interval"],
        callback=callbacks,
    )
    # Save.
    model.save(output_dir + f"/models/{run.id}/latest_model")
    # Close the run.
    run.finish()


@click.command()
@click.option("-c", "--checkpoint", required=True)
@click.option("-p", "--demo_path", required=False)
@click.option("-e", "--eval_demo_path", required=False, default=None)
@click.option("-o", "--output_dir", required=False)
@click.option("-w", "--wandb_activate", is_flag=True, default=False)
@click.option("-d", "--device", default="cuda:0")
@click.option("-no_core", "--no_use_wandb_core", is_flag=True, default=False)
def main(
    checkpoint,
    demo_path,
    eval_demo_path,
    output_dir,
    wandb_activate,
    device,
    no_use_wandb_core,
):
    if not no_use_wandb_core:
        wandb.require("core")

    train_residual_policy(
        checkpoint,
        demo_path,
        eval_demo_path,
        output_dir,
        wandb_activate,
        device,
    )


if __name__ == "__main__":
    main()
