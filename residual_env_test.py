"""
This script provides methods for comparing a residual policy that complements
a diffusion policy for the push-T task to the base policy.
"""

import pathlib

import click
import cv2
from datetime import datetime
import dill
import gymnasium as gym
import hydra
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import TD3, SAC

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from rl_helpers.env_helpers import load_dp_policy, visualize, visualize_two_images
from diffusion_policy.env.pusht.pusht_image_residual_env import PushTImageResidualEnv
from stable_baselines3.common.env_checker import check_env
from gymnasium.utils.env_checker import check_env as gymnasium_check_env


def test_registration(base_checkpoint):
    for device in ["cpu", "cuda:0"]:
        # Load the checkpoint.
        print("Loading the base policy...")
        base_policy, cfg = load_dp_policy(base_checkpoint, device)

        # Register the push T residual environment and create one.
        gym.envs.registration.register(
            id="PushTImageResidual-v0",
            entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
            max_episode_steps=100,
            kwargs={
                "config": cfg,
                "base_policy": base_policy,
            },
        )
        env = gym.make("PushTImageResidual-v0")

def test_make_env(base_checkpoint):
    for device in ["cpu", "cuda:0"]:
        # Load the checkpoint.
        print("Loading the base policy...")
        base_policy, cfg = load_dp_policy(base_checkpoint, device)

        env = PushTImageResidualEnv(
            cfg,
            base_policy,
        )

def test_reset(base_checkpoint, discrete_actions=False):
    for device in ["cpu", "cuda:0"]:
        # Load the checkpoint.
        print("Loading the base policy...")
        base_policy, cfg = load_dp_policy(base_checkpoint, device)

        # Register the push T residual environment and create one.
        gym.envs.registration.register(
            id="PushTImageResidual-v0",
            entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
            kwargs={
                "config": cfg,
                "base_policy": base_policy,
                "use_discrete_actions": discrete_actions,
            },
        )

        env1 = gym.make("PushTImageResidual-v0")
        env2 = PushTImageResidualEnv(
            cfg,
            base_policy,
            use_discrete_actions=discrete_actions,
        )
        # Test that the envs with the same seed result in the same obs.
        for env in [env1, env2]:
            for i in range(5):
                obs1, info1 = env.reset(seed=5+i)
                obs2, info2 = env.reset(seed=5+i)
                assert (obs1 == obs2).all()
                assert (info1["pos_agent"] == info2["pos_agent"]).all()

        env1 = gym.make("PushTImageResidual-v0")
        env2 = PushTImageResidualEnv(
            cfg,
            base_policy,
            use_discrete_actions=discrete_actions,
        )
        # Test that env without prescribed seed result in different obs.
        for env in [env1, env2]:
            for _ in range(5):
                obs1, _ = env.reset()
                obs2, _ = env.reset()
                assert not ((obs1 == obs2).all())

        env = gym.make("PushTImageResidual-v0")
        # Test that after seeding the env the following resets are deterministic.
        obs_first_pass = []
        obs, _ = env.reset(seed=1048)
        obs_first_pass.append(obs)
        for _ in range(5):
            previous_obs = obs
            obs, _ = env.reset()
            assert not (previous_obs == obs).all()
            obs_first_pass.append(obs)

        obs_second_pass = []
        obs, _ = env.reset(seed=1048)
        obs_second_pass.append(obs)
        for _ in range(5):
            previous_obs = obs
            obs, _ = env.reset()
            assert not (previous_obs == obs).all()
            obs_second_pass.append(obs)

        for i in range(len(obs_first_pass)):
            assert (obs_first_pass[i] == obs_second_pass[i]).all()

def test_step(base_checkpoint, visualize_render=True, discrete_actions=False):
    for device in ["cpu", "cuda:0"]:
        # Load the checkpoint.
        print("Loading the base policy...")
        base_policy, cfg = load_dp_policy(base_checkpoint, device)

        env1 = PushTImageResidualEnv(
            cfg,
            base_policy,
            use_discrete_actions=discrete_actions,
        )
        env2 = PushTImageResidualEnv(
            cfg,
            base_policy,
            use_discrete_actions=discrete_actions,
        )

        # Test that envs diverge with different residual actions.
        obs1, _ = env1.reset(seed=5)
        obs2, _ = env2.reset(seed=5)

        for i in range(50):
            obs1, _, _, _, _ = env1.step(
                np.zeros(2) if not discrete_actions else env1.discrete_action_zero)
            obs2, _, _, _, _ = env2.step(
                np.ones(2) if not discrete_actions else 0)
        assert not ((obs1==obs2).all())

        # Test that envs have same obs with the same actions.
        obs1, _ = env1.reset(seed=5)
        obs2, _ = env2.reset(seed=5)
        im1 = env1.render()
        im2 = env2.render()
        if visualize_render:
            visualize_two_images(im1, im2, title="determinism test")

        for i in range(50):
            obs1, _, _, _, _ = env1.step(np.ones(2) if not discrete_actions else 0)
            obs2, _, _, _, _ = env2.step(np.ones(2) if not discrete_actions else 0)
            im1 = env1.render()
            im2 = env2.render()
            if visualize_render:
                visualize_two_images(im1, im2, title="determinism test")
        # This should be replaces with an assert once the policy eval determinism is fixed.
        if not ((obs1==obs2).all()):
            print("---------------")
            print("WARNING, the environments should be the same.")


def test_obs(base_checkpoint, discrete_actions=False):
    # Test that obs are contained in the obs_space.
    for device in ["cpu", "cuda:0"]:
        # Load the checkpoint.
        print("Loading the base policy...")
        base_policy, cfg = load_dp_policy(base_checkpoint, device)

        env = PushTImageResidualEnv(
            cfg,
            base_policy,
            use_discrete_actions=discrete_actions,
        )

        # Test that envs diverge with different residual actions.
        obs, _ = env.reset()

        for i in range(100):
            obs, _, _, _, _ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs), f"obs: {obs}"


def test_episode_limit(base_checkpoint):
    EPISODE_LIMIT = 100
    for device in ["cpu", "cuda:0"]:
        # Load the checkpoint.
        print("Loading the base policy...")
        base_policy, cfg = load_dp_policy(base_checkpoint, device)

        # Register the push T residual environment and create one.
        gym.envs.registration.register(
            id="PushTImageResidual-v0",
            entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
            max_episode_steps=EPISODE_LIMIT,
            kwargs={
                "config": cfg,
                "base_policy": base_policy,
            },
        )
        env = gym.make("PushTImageResidual-v0")
        env.reset(seed=5)

        i = 0
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(np.zeros(2))
            done = truncated
            i += 1
        assert i == EPISODE_LIMIT

def test_success(base_checkpoint, visualize_render=True, discrete_actions=False):
    EPISODE_LIMIT = 100
    for device in ["cpu", "cuda:0"]:
        # Load the checkpoint.
        print("Loading the base policy...")
        base_policy, cfg = load_dp_policy(base_checkpoint, device)

        # Register the push T residual environment and create one.
        gym.envs.registration.register(
            id="PushTImageResidual-v0",
            entry_point="diffusion_policy.env.pusht.pusht_image_residual_env:PushTImageResidualEnv",
            max_episode_steps=EPISODE_LIMIT,
            kwargs={
                "config": cfg,
                "base_policy": base_policy,
                "robot_init_x_range": [250, 251],
                "robot_init_y_range": [80, 81],
                "object_init_x_range": [250, 251],
                "object_init_y_range": [100, 101],
                "object_init_angle_default": 0,
                "object_init_angle_range": 1e-6,
                "goal_pose" : np.array([250, 220, 0]),
                "use_discrete_actions":discrete_actions,
                "success_threshold":0.7,
                "success_termination":True,
            },
        )
        env1 = gym.make("PushTImageResidual-v0")

        env2 = PushTImageResidualEnv(
            cfg,
            base_policy,
            use_discrete_actions=discrete_actions,
            success_threshold=0.7,
            success_termination=True,
        )
        env2.robot_init_x_range = [250, 251]
        env2.robot_init_y_range = [80, 81]
        env2.object_init_x_range = [250, 251]
        env2.object_init_y_range = [100, 101]
        env2.object_init_angle_default = 0
        env2.object_init_angle_range = 1e-6
        env2._goal_pose = np.array([250, 220, 0])  # x, y, theta (in radians)

        for env in [env1, env2]:
            env.reset(seed=1)
            im = env.render()
            if visualize_render:
                visualize(im, "init")

            i = 0
            done = False
            while not done:
                # This residual action results in success.
                _, _, terminated, truncated, _ = env.step(
                    np.array([0,1]) if not discrete_actions else 14)
                im = env.render()
                if visualize_render:
                    visualize(im, "init")
                done = terminated
                i += 1
            assert i < EPISODE_LIMIT
            assert truncated is False

def test_gym_check_env(base_checkpoint, discrete_actions=False):
    device = "cuda:0"
    # Load the checkpoint.
    print("Loading the base policy...")
    base_policy, cfg = load_dp_policy(base_checkpoint, device)
    env = PushTImageResidualEnv(
        cfg,
        base_policy,
        use_discrete_actions=discrete_actions,
    )
    check_env(env)
    gymnasium_check_env(env)

checkpoint = "data/weak_policy/pusht_image_downsampled_25_latest.ckpt"

@click.command()
@click.option("-b", "--base_checkpoint", default=checkpoint)

def main(base_checkpoint):

    test_registration(base_checkpoint)
    test_make_env(base_checkpoint)
    test_episode_limit(base_checkpoint)

    for discrete_actions in [True, False]:
        test_reset(base_checkpoint, discrete_actions=discrete_actions)
        test_step(base_checkpoint, discrete_actions=discrete_actions)
        test_obs(base_checkpoint, discrete_actions=discrete_actions)
        test_success(base_checkpoint, discrete_actions=discrete_actions)
        test_gym_check_env(base_checkpoint, discrete_actions=discrete_actions)


if __name__ == "__main__":
    main()
