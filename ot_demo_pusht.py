import numpy as np
import click
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
import pygame
import dill
import hydra
import torch
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.env.pusht.pusht_image_residual_env import PushTImageResidualEnv
from rl_helpers.env_helpers import (
    Plotter, rlfh_reward_model, load_dp_policy,
    extract_features_for_ot_calculation, extract_features_from_env_demo)
from stable_baselines3.common.optimal_transport_utils import compute_ot_reward
from pygame.locals import *


checkpoint = "data/fish/pusht_image_13ptz47a_latest.ckpt"
od_demo_path = "data/pusht/pusht_demo.zarr"

@click.command()
@click.option('-o', '--output', required=True)
@click.option('-rs', '--render_size', default=96, type=int)
@click.option('-hz', '--control_hz', default=10, type=int)
@click.option('-c', '--checkpoint', default=checkpoint, type=str)
@click.option('-t', '--target_demo_path', default=od_demo_path, type=str)
@click.option('-hf', '--hf_checkpoint', default=None)

def main(output, render_size, control_hz, checkpoint, target_demo_path, hf_checkpoint):
    """
    Collect demonstration for the Push-T task.

    Usage: python demo_pusht.py -o data/pusht_demo.zarr

    This script is compatible with both Linux and MacOS.
    Hover mouse close to the blue circle to start.
    Push the T block into the green area.
    The episode will automatically terminate if the task is succeeded.
    Press "Q" to exit.
    Press "R" to retry.
    Hold "Space" to pause.
    """

    device = "cuda:0"
    plotter = Plotter(
                 plot_name="OT reward to OD-frame",
                 num_channels=5,
                 fig_size=[6, 4],
                 y_label='reward',
                 x_label='Time',
                 channel_labels=[
                     "coverage", "keypoint", "OT",
                     "OT + K_HF*HF_correction", "RLHF"],
                 show_legend=True
                 )
    policy, cfg = load_dp_policy(checkpoint, device)
    r_env = PushTImageResidualEnv(
        config=cfg,
        base_policy=policy,
        demo_path=None,
        num_demos=None,
    )

    if hf_checkpoint is not None:
        # Load RLHF model
        rlhf_model = rlfh_reward_model(hf_checkpoint)

    # Parse target demos
    target_demos = r_env.parse_demos(target_demo_path)
    TARGET_DEMO_ID = 0
    demo = target_demos[TARGET_DEMO_ID]
    # Specify observation type: encoding or image
    OBS_TYPE = "encoding"
    target_features = extract_features_from_env_demo(demo, OBS_TYPE, device)
    # Specify whether to use the whole trajectory as the target or only the final frame.
    USE_TARGET_TRAJ = False
    if USE_TARGET_TRAJ:
        target = target_features
    else:
        target = target_features[-1:]

    # create replay buffer in read-write mode
    replay_buffer = ReplayBuffer.create_from_path(output, mode='a')

    # create PushT env with keypoints
    kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()
    env = PushTKeypointsEnv(render_size=render_size, render_action=False, **kp_kwargs)
    # Override goal configuration.
    env.set_goal_config(np.array([400,256,np.pi/8]), pygame.Color('LightGreen'))
    env.success_threshold = 0.85

    agent = env.teleop_agent()
    clock = pygame.time.Clock()

    # episode-level while loop
    while True:
        episode = list()
        # record in seed order, starting with 0
        seed = replay_buffer.n_episodes
        print(f'starting seed {seed}')

        # set seed for env
        env.seed(seed)

        # reset env and get observations (including info and render for recording)
        obs, info = env.reset()
        info = env._get_info()
        img = env.render(mode='human')

        # loop state
        retry = False
        pause = False
        done = False
        plan_idx = 0
        pygame.display.set_caption(f'plan_idx:{plan_idx}')
        frame = 0
        plotter.reset()
        hf_reward = 0
        # step-level while loop
        while not done:
            # process keypress events
            keys_pressed = pygame.key.get_pressed()
            keyboard_events = pygame.event.get()
            for event in keyboard_events:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        # hold Space to pause
                        plan_idx += 1
                        pygame.display.set_caption(f'plan_idx:{plan_idx}')
                        pause = True
                    elif event.key == pygame.K_r:
                        # press "R" to retry
                        retry=True
                    elif event.key == pygame.K_q:
                        # press "Q" to exit
                        exit(0)
                if event.type == pygame.KEYUP:
                    if event.key == pygame.K_SPACE:
                        pause = False

            # handle control flow
            if retry:
                break
            if pause:
                continue

            # get action from mouse
            # None if mouse is not close to the agent
            act = agent.act(obs)
            if not act is None:
                # teleop started
                # state dim 2+3
                state = np.concatenate([info['pos_agent'], info['block_pose']])
                # discard unused information such as visibility mask and agent pos
                # for compatibility
                keypoint = obs.reshape(2,-1)[0].reshape(-1,2)[:9]
                data = {
                    'img': img,
                    'state': np.float32(state),
                    'keypoint': np.float32(keypoint),
                    'action': np.float32(act),
                    'n_contacts': np.float32([info['n_contacts']])
                }
                episode.append(data)
                source = extract_features_for_ot_calculation(
                    r_env, img, info['pos_agent'], act, OBS_TYPE, device)

                ot_reward = compute_ot_reward(source, target)
                hf_reward += compute_hf_reward(keys_pressed)
                if hf_checkpoint is not None:
                    rlhf_reward = compute_rlhf_reward(
                        rlhf_model, prev_img/255, img/255, action, np.array(done).reshape((1,-1)))
                else:
                    rlhf_reward = 0
                # scaled reward for better visualization.
                coverage_reward = 50 * info["coverage_reward"]
                keypoint_reward = 50 * info["keypoint_reward"]
                K_HF = 2
                plotter._update_plot(frame, [coverage_reward, keypoint_reward, ot_reward[0], ot_reward[0]+K_HF*hf_reward, rlhf_reward])

            # step env and render
            prev_img = np.copy(img)
            obs, reward, done, info = env.step(act)

            img = env.render(mode='human')
            frame +=1

            # regulate control frequency
            clock.tick(control_hz)
        if not retry:
            # save episode buffer to replay buffer (on disk)
            data_dict = dict()
            for key in episode[0].keys():
                data_dict[key] = np.stack(
                    [x[key] for x in episode])
            replay_buffer.add_episode(data_dict, compressors='disk')
            print(f'saved seed {seed}')
        else:
            print(f'retry seed {seed}')


def compute_hf_reward(keys_pressed):
    # Naive implementation of Human Feedback.
    # The user can add +1/-1 by pressing "d" and "a"
    # keys respectively.
    reward = 0
    if keys_pressed[pygame.K_d]:
        reward += 1
    if keys_pressed[pygame.K_a]:
        reward -= 1

    return reward

def compute_rlhf_reward(hf_model, prev_obs, obs, action, done):
    reward = hf_model.predict_processed(prev_obs, action, obs, done)
    return reward

if __name__ == "__main__":
    main()
