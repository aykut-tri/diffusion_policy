"""
This script provides methods for comparing a residual policy that complements
a diffusion policy for the push-T task to the base policy.

This method works for both stable-baselines3 and d3rlpy policies.
"""

import pathlib

import click
import d3rlpy
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import yaml

from datetime import datetime
from d3rlpy import load_learnable
from d3rlpy.base import LearnableBase
from d3rlpy.envs import seed_env
from stable_baselines3 import DDPG, SAC, TD3, DQN, PPO

from rl_helpers.env_helpers import load_dp_policy, visualize_two_images

sb3_models = {
    # Off-policy algorithms.
    "td3": TD3,
    "ddpg": DDPG,
    "sac": SAC,
    "dqn": DQN,  # uses discrete actions
    # On-policy algoritmhs.
    "ppo": PPO,
}


def compare_policies(
    env_base: gym.Env,
    env_eval: gym.Env,
    policy_eval,
    output_dir: str,
    seed=100000,
    max_episodes=5,
    use_discrete_actions=False,
):
    """Compare a residual policy to a base diffusion policy."""
    done = False
    done_base = False
    done_eval = False
    logged_info_base = False
    logged_info_eval = False
    num_steps = 0
    num_episodes = 0
    # Reset the environments.
    obs_base, _ = env_base.reset(seed=seed)
    obs_eval, _ = env_eval.reset(seed=seed)
    # Initialize stats.
    stats = {}
    stats["base_ep_len"] = []
    stats["eval_ep_len"] = []
    stats["base_success"] = []
    stats["eval_success"] = []
    stats["base_total_rew"] = []
    stats["eval_total_rew"] = []
    # Visualize the initial configurations.
    im_base = env_base.render()
    im_eval = env_eval.render()
    im_title = "Base (Left) and Residual (Right) Policies"
    visualize_two_images(im_base, im_eval, title=im_title)

    # Set the log file path.
    filepath = output_dir + "/eval_stats.csv"
    eval_log = {}

    # Save images for the base and eval envs, save as gif when finished
    base_images = []
    eval_images = []
    rew_base = 0.0
    rew_eval = 0.0
    cum_rew_base = 0
    cum_rew_eval = 0
    num_successes_base = 0
    num_successes_eval = 0
    while num_episodes < max_episodes:
        # Step the base environment with zero residual actions.
        if not done_base:
            _, rew, terminated_base, truncated_base, info_base = env_base.step(
                np.zeros(2)
                if not use_discrete_actions
                else env_base.discrete_action_zero
            )
            rew_base += rew
        # Step the eval environment with the residual actions.
        if not done_eval:
            if isinstance(policy_eval, LearnableBase):
                # Add an initial batch dimension to the observation.
                obs = np.expand_dims(obs_eval, axis=0)
                # Sample the policy.
                action = policy_eval.predict(obs)[0]
            else:
                # Sample the sb3 policy.
                action, _ = policy_eval.predict(obs_eval, deterministic=True)
            obs_eval, rew, terminated_eval, truncated_eval, info_eval = env_eval.step(
                action if not use_discrete_actions else int(action)
            )
            rew_eval += rew
        # Visualize.
        im_base = env_base.render()
        im_eval = env_eval.render()
        visualize_two_images(im_base, im_eval, title=im_title)

        base_images.append(im_base)
        eval_images.append(im_eval)

        # Count the number of steps within the episode.
        num_steps += 1
        # Check end conditions.
        if terminated_base:
            if not logged_info_base:
                if env_base.success_termination:
                    num_successes_base += 1
                done_base = True
                print(
                    f"Base env succeeded at step {num_steps} in Episode {num_episodes}"
                )
                stats["base_ep_len"].append(num_steps)
                stats["base_success"].append(True)
                logged_info_base = True
        if truncated_base:
            if not logged_info_base:
                done_base = True
                print(
                    f"Base env timed out at step {num_steps} in Episode {num_episodes}"
                )
                stats["base_ep_len"].append(num_steps)
                if info_base["is_success"] and not env_base.success_termination:
                    num_successes_base += 1
                    stats["base_success"].append(True)
                else:
                    stats["base_success"].append(False)
                logged_info_base = True
        if terminated_eval:
            if not logged_info_eval:
                if env_eval.success_termination:
                    num_successes_eval += 1
                done_eval = True
                print(
                    f"Eval env succeeded at step {num_steps} in Episode {num_episodes}"
                )
                stats["eval_ep_len"].append(num_steps)
                stats["eval_success"].append(True)
                logged_info_eval = True
        if truncated_eval:
            if not logged_info_eval:
                done_eval = True
                print(
                    f"Eval env timed out at step {num_steps} in Episode {num_episodes}"
                )
                stats["eval_ep_len"].append(num_steps)
                if info_eval["is_success"] and not env_eval.success_termination:
                    num_successes_eval += 1
                    stats["eval_success"].append(True)
                else:
                    stats["eval_success"].append(False)
                logged_info_eval = True
        done = done_base and done_eval
        # End the episode and reset params.
        if done:
            seed += 1
            obs_base, _ = env_base.reset(seed=seed)
            obs_eval, _ = env_eval.reset(seed=seed)
            stats["base_total_rew"].append(rew_base)
            stats["eval_total_rew"].append(rew_eval)
            print(f"Base total reward: {rew_base}")
            print(f"Eval total reward: {rew_eval}")
            cum_rew_base += rew_base
            cum_rew_eval += rew_eval
            avg_rew_base = cum_rew_base / (num_episodes + 1)
            avg_rew_eval = cum_rew_eval / (num_episodes + 1)
            print(f"Base average total reward: {avg_rew_base}")
            print(f"Eval average total reward: {avg_rew_eval}")
            print(f"Base num successes: {num_successes_base}/{num_episodes+1}")
            print(f"Eval num successes: {num_successes_eval}/{num_episodes+1}\n")

            rew_base = 0.0
            rew_eval = 0.0
            done = False
            done_base = False
            done_eval = False
            logged_info_base = False
            logged_info_eval = False
            num_steps = 0
            # Log the data.
            eval_log = {
                "base_ep_len": stats["base_ep_len"][-1],
                "eval_ep_len": stats["eval_ep_len"][-1],
                "base_success": stats["base_success"][-1],
                "eval_success": stats["eval_success"][-1],
                "base_total_rew": stats["base_total_rew"][-1],
                "eval_total_rew": stats["eval_total_rew"][-1],
            }
            df = pd.DataFrame(eval_log, index=[num_episodes])
            df.to_csv(filepath, mode="a", header=True if num_episodes == 0 else False)
            # Convert the images into a gif and save.
            import imageio

            im_hstacks = []
            for i in range(max(len(base_images), len(eval_images))):
                im_base = base_images[i] if i < len(base_images) else base_images[-1]
                im_test = eval_images[i] if i < len(eval_images) else eval_images[-1]
                im_hstacks.append(np.hstack((im_base, im_test)))
            imageio.mimsave(
                output_dir + "/episode_" + str(num_episodes) + ".gif",
                im_hstacks,
            )
            base_images = []
            eval_images = []
            num_episodes += 1

    # Report the stats.
    print("Mean total reward:")
    print(f"\tbase: {np.mean(stats['base_total_rew'])}")
    print(f"\teval: {np.mean(stats['eval_total_rew'])}")
    print("Mean episode length:")
    print(f"\tbase: {np.mean(stats['base_ep_len'])}")
    print(f"\teval: {np.mean(stats['eval_ep_len'])}")
    print("Success rate:")
    print(f"\tbase: {np.sum(stats['base_success'])}/{max_episodes}")
    print(f"\teval: {np.sum(stats['eval_success'])}/{max_episodes}")

    # Wait for user input before exiting.
    input("Evaluation completed. Press Enter to exit.")


@click.command()
@click.option("-b", "--base_checkpoint", required=True)
@click.option("-e", "--eval_checkpoint", required=True)
@click.option("-o", "--output_dir", required=True)
@click.option("--num_episodes", default=200)
@click.option("-d", "--device", default="cuda:0")
@click.option("--use_training_reward", is_flag=True, default=False)
def main(
    base_checkpoint,
    eval_checkpoint,
    output_dir,
    num_episodes,
    device,
    use_training_reward,
):
    # Get the RL config (yaml file) based on the eval checkpoint.
    eval_ckp = pathlib.Path(eval_checkpoint)
    run_id = eval_ckp.parent.name
    rl_config_path = f"{eval_ckp.parent.parent.parent}/configs/{run_id}/config.yaml"
    with open(rl_config_path, "r") as file:
        rl_config = yaml.safe_load(file)

    # Set up the output directory.
    if output_dir:
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = f"{output_dir}/{run_id}/{timestamp}"
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load the base policy.
    print("Loading the base policy...")
    base_policy, cfg = load_dp_policy(base_checkpoint, device)

    # Get the RL algorithm.
    rl_algorithm = rl_config.get("algorithm", None)

    # Check the success conditions based on the user argument.
    if use_training_reward:
        success_bonus = rl_config["success_bonus"]
        success_termination = rl_config["success_termination"]
    else:
        success_bonus = 0.0
        success_termination = True

    # Register the push T residual environment and create one.
    gym.envs.registration.register(
        id="PushTImageResidual-v0",
        entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
        max_episode_steps=None,
        kwargs={
            "config": cfg,
            "base_policy": base_policy,
            "reward_type": rl_config["reward_type"],
            "goal_pose": rl_config["task_config"]["goal_pose"],
            "episode_length": rl_config["max_episode_steps"],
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
            "success_bonus": success_bonus,
            "success_termination": success_termination,
            "use_discrete_actions": True if rl_algorithm == "dqn" else False,
        },
    )
    env_base = gym.make("PushTImageResidual-v0")
    env_test = gym.make("PushTImageResidual-v0")

    # Load the residual policy to be evaluated.
    if rl_algorithm in sb3_models.keys():
        residual_policy = sb3_models[rl_algorithm].load(eval_checkpoint)
        # Set the seeds.
        np.random.seed(rl_config["random_seed"])
        torch.manual_seed(rl_config["random_seed"])
        sb3_models[rl_algorithm].set_random_seed(rl_config["random_seed"])
    else:
        residual_policy = load_learnable(eval_checkpoint)
        # Set the seeds.
        d3rlpy.seed(rl_config["random_seed"])
        seed_env(env_base, rl_config["random_seed"])
        seed_env(env_test, rl_config["random_seed"])

    # Run the comparison.
    compare_policies(
        env_base=env_base,
        env_eval=env_test,
        policy_eval=residual_policy,
        output_dir=output_dir,
        max_episodes=num_episodes,
        seed=rl_config["random_seed"],
        use_discrete_actions=True if rl_algorithm == "dqn" else False,
    )


if __name__ == "__main__":
    main()
