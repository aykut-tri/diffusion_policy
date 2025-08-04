"""
This script saves policy rollouts.
"""

import pathlib
import pickle
import click
import cv2
from datetime import datetime
import dill
import gymnasium as gym
import hydra
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3
import cv2
import os

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from rl_helpers.env_helpers import visualize, load_dp_policy

# RL training configuration.
rl_config = {
    "max_episode_steps": 200,
}


def run_and_save_episode(env, seed, save_dir, preffix=""):
    done = False
    terminated = False
    truncated = False
    num_steps = 0
    images = []
    terminated_list = []
    truncated_list = []
    actions = []
    info_list = []
    dt = 1 # in ms for visualization
    # Reset the environments.
    obs, info = env.reset(seed=seed)

    # Visualize the initial configurations.
    im = env.render()
    visualize(im, dt_ms=dt)

    while not done:
        # Defaulting to the base policy by setting a zero residual.
        # This should be changed depending on the data collection strategy.
        action = np.zeros(2)
        actions.append(action)
        images.append(im)
        terminated_list.append(terminated)
        truncated_list.append(truncated)
        info_list.append(info)

        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        im = env.render()
        visualize(im, dt_ms=dt)
        num_steps += 1

    out_dir = {
        "images": images,
        "terminated_list": terminated_list,
        "truncated_list": truncated_list,
        "actions": actions,
        "info": info_list,
    }
    file = os.path.join(save_dir, f"episode_{preffix}.pkl")
    with open(file,'wb') as f:
        pickle.dump(out_dir, f)

    width = images[0].shape[0]
    height = images[0].shape[1]
    mfile = os.path.join(save_dir, f"episode_{preffix}.avi")
    fps = 60
    video = cv2.VideoWriter(mfile, 0, fps, (width,height))
    for image in images:
        video.write(image)
    video.release()

checkpoint = "data/fish/pusht_image_faster_zvh4w3w3_latest.ckpt"

@click.command()
@click.option("-b", "--base_checkpoint",  default=checkpoint, type=str)
@click.option("-o", "--output_dir", required=True)
@click.option("--num_episodes", default=20)
@click.option("-d", "--device", default="cuda:0")
def main(base_checkpoint, output_dir, num_episodes, device):
    # Set up the output directory.
    if output_dir:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load the checkpoint.
    print("Loading the base policy...")
    base_policy, cfg = load_dp_policy(checkpoint, device)

    # Register the push T residual environment and create one.
    gym.envs.registration.register(
        id="PushTImageResidual-v0",
        entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
        max_episode_steps=rl_config["max_episode_steps"],
        kwargs={
            "config": cfg,
            "base_policy": base_policy,
        },
    )
    env = gym.make("PushTImageResidual-v0")
    seed = 1048

    for i in range(num_episodes):
        print(f"Collecting episode {i}")
        run_and_save_episode(env, seed, output_dir, preffix=str(i))


if __name__ == "__main__":
    main()
