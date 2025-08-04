"""
This script visualizes the predicted Q values of expert demonstrations 
using the critic network of a residual policy.
"""

import pathlib
import collections

import click
import gymnasium as gym
import numpy as np
import yaml
import torch
import cv2
from copy import copy
from datetime import datetime
from diffusion_policy.common.replay_buffer import ReplayBuffer
from matplotlib import pyplot as plt

from d3rlpy import load_learnable
from d3rlpy.base import LearnableBase

from rl_helpers.env_helpers import load_dp_policy
from train_sb3_pusht import policy_models


@click.command()
@click.option("-e", "--eval_checkpoint", required=True)
@click.option("-b", "--base_checkpoint", required=True)
@click.option("-d", "--demos_path", required=True)
@click.option("-o", "--output_dir", required=True)
@click.option("-s", "--save_plots", is_flag=True, default=False)
@click.option("-v", "--save_videos", is_flag=True, default=False)
def main(
    eval_checkpoint, base_checkpoint, demos_path, output_dir, save_plots, save_videos
):
    # Get the rl config (yaml file) from the eval checkpoint.
    eval_ckp = pathlib.Path(eval_checkpoint)
    run_id = eval_ckp.parent.name
    rl_config_path = f"{eval_ckp.parent.parent.parent}/configs/{run_id}/config.yaml"

    # Set up the output directory.
    if output_dir:
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = f"{output_dir}/{run_id}/{timestamp}"
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    with open(rl_config_path, "r") as file:
        rl_config = yaml.safe_load(file)

    # Load the checkpoint.
    print("Loading the base policy...")
    base_policy, cfg = load_dp_policy(base_checkpoint, "cuda:0")

    # Load the residual policy.
    rl_algorithm = rl_config.get("algorithm", None)
    if rl_algorithm in policy_models.keys():
        residual_policy = policy_models[rl_algorithm].load(eval_checkpoint)
    else:
        residual_policy = load_learnable(eval_checkpoint)

    gym.envs.registration.register(
        id="PushTImageResidual-v0",
        entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
        kwargs={
            "config": cfg,
            "base_policy": base_policy,
            "reward_type": rl_config["reward_type"],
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
            "use_discrete_actions": True if rl_algorithm == "dqn" else False,
        },
    )

    env = gym.make("PushTImageResidual-v0")

    # Load the demo.
    demos = ReplayBuffer.copy_from_path(demos_path, keys=["img", "state", "action"])

    n_obs_steps = cfg["n_obs_steps"]
    n_act_steps = cfg["n_action_steps"]
    action_mag = rl_config["residual_action_mag"]
    num_demos = demos.n_episodes
    for i in range(num_demos):
        # Get the images, actions, and states from the demo.
        start, stop = demos.get_episode_slice(i).start, demos.get_episode_slice(i).stop
        images = demos["img"][start:stop]
        actions = demos["action"][start:stop]
        normalized_images = np.transpose(images / 255, (0, 3, 1, 2))
        agent_pos = demos["state"][start:stop, :2]  # in pixels
        block_pos = demos["state"][start:stop, 2:4]  # in pixels
        block_rot = demos["state"][start:stop, 4]  # in radians
        # Build the observation for the base policy and get the encoding.
        obs_dict = {"image": normalized_images, "agent_pos": agent_pos}
        obs_np = env.encode_observation(
            obs_dict, is_single_step=False, add_first_dim=False
        )

        act_idx = -1
        if rl_algorithm != "dqn":
            norm_res_action = np.empty((stop - start, 2))
        else:
            discrete_actions = np.zeros((stop - start, 1))
        base_actions = np.zeros_like(actions)

        for t_step in range(stop - start):
            # Form the observation for the base policy.
            obs = {
                "image": normalized_images[t_step],
                "agent_pos": agent_pos[t_step],
                "block_pos": block_pos[t_step],
                "block_rot": block_rot[t_step],
            }
            # Initialize the observation deque.
            if t_step == 0:
                env.unwrapped.obs_deque = collections.deque(
                    [obs] * n_obs_steps, maxlen=n_obs_steps
                )
            else:
                env.unwrapped.obs_deque.append(obs)

            obs_dict_np = env.get_obs_from_deque()
            obs_dict = env.format_observation(obs_dict_np)
            # Sample an action horizon from the base policy.
            if act_idx < 0 or act_idx >= n_act_steps:
                action_horizon = env.sample_base_policy(obs_dict)
                act_idx = 0
            base_action = action_horizon[0][act_idx]  # in pixels
            # Calculate the normalized residual action.
            if rl_algorithm != "dqn":
                norm_res_action[t_step, :] = (
                    actions[t_step] - base_action
                ) / action_mag
            else:
                discrete_actions[t_step] = env.find_nearest_neighbor(
                    actions[t_step] - base_action
                )
            base_actions[t_step] = base_action

            act_idx += 1
        # Add normalized base actions to the observation.
        obs = env.add_normalized_base_action(obs_np, base_actions)

        # Evaluate the critic to get the Q values.
        if isinstance(residual_policy, LearnableBase):
            Q_vals = residual_policy.predict_value(obs, norm_res_action)
        else:
            obs = torch.from_numpy(obs).to("cuda:0").float()
            if rl_algorithm != "dqn":
                residual_action = torch.from_numpy(norm_res_action).to("cuda:0").float()
                with torch.no_grad():
                    Q_vals = residual_policy.critic.q1_forward(obs, residual_action)
            else:
                residual_action = torch.from_numpy(discrete_actions).to("cuda:0").long()
                with torch.no_grad():
                    Q_vals_ = residual_policy.q_net(obs)  # Q values for all actions
                # Get the Q values for the discrete actions taken.
                indices = torch.arange(Q_vals_.size(0)).unsqueeze(-1)
                Q_vals = Q_vals_[indices, residual_action]
            Q_vals = Q_vals.detach().cpu().numpy()

        # Plot Q values vs. time.
        Q_vals = np.squeeze(Q_vals)
        time = np.arange(stop - start)
        plt.plot(time, Q_vals[:])
        plt.xlabel("Time Step")
        plt.ylabel("Q Value")
        plt.title(f"Episode {i}")

        if save_plots:
            plt.savefig(f"{output_dir}/Q_vals_for_demo_{i}.png")
            plt.close()
        else:
            plt.show()

        def rescale_vector(vector):
            """
            Rescale the action/position according to the action space and render size.
            """
            v_ = copy(vector)
            for i, v in enumerate(vector):
                v_[i] = (
                    v
                    / env.unwrapped.base_action_space.high[i]
                    * env.unwrapped.render_size
                )
            return v_

        if save_videos:
            episode_images = []
            for t_step in range(stop - start):
                img = images[t_step] / 255
                base_action = rescale_vector(base_actions[t_step] - agent_pos[t_step])
                res_action = rescale_vector(
                    residual_action[t_step].cpu().numpy()
                    * rl_config["residual_action_mag"]
                )

                img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

                # Calculate the start and end points of the arrows.
                plot_scale = 2  # Scale the arrows for better visualization.
                current_plus_base = (
                    rescale_vector(agent_pos[t_step]) + base_action * plot_scale
                )
                start_point_base = tuple(rescale_vector(agent_pos[t_step]).astype(int))
                end_point_base = tuple((current_plus_base).astype(int))
                start_point_res = tuple((current_plus_base).astype(int))
                end_point_res = tuple(
                    (start_point_res + res_action * plot_scale).astype(int)
                )

                # Draw the arrows on the image.
                img_cv = cv2.arrowedLine(
                    img_cv,
                    start_point_base,
                    end_point_base,
                    (0, 0, 1),
                    1,
                    tipLength=0.3,
                )
                img_cv = cv2.arrowedLine(
                    img_cv, start_point_res, end_point_res, (1, 0, 0), 1, tipLength=0.3
                )

                # Convert the image back to RGB format for displaying.
                img = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

                # Make an image which plots both the environment and the Q values.
                time = np.arange(t_step+1)
                fig, axs = plt.subplots(2, 1)
                axs[0].cla()
                axs[1].cla()
                axs[0].imshow(img)
                axs[1].plot(time, Q_vals[:t_step+1])
                axs[1].set_xlabel("Time Step")
                axs[1].set_ylabel("Q Value")
                fig.suptitle(f"Episode {i}")
                plt.tight_layout()
                plt.close(fig)
                fig.canvas.draw()
                image_from_plot = np.frombuffer(
                    fig.canvas.tostring_rgb(), dtype=np.uint8
                )
                img = image_from_plot.reshape(
                    fig.canvas.get_width_height()[::-1] + (3,)
                )
                episode_images.append(img)

            # Save the episode as a video.
            episode_images = np.stack(episode_images)
            out = cv2.VideoWriter(
                f"{output_dir}/Episode_{i}.avi",
                cv2.VideoWriter_fourcc(*"DIVX"),
                10,
                (episode_images.shape[2], episode_images.shape[1]),
            )
            for j in range(episode_images.shape[0]):
                out.write(episode_images[j])
            out.release()
            print(f"Saved video for episode {i}.")

if __name__ == "__main__":
    main()
