"""
This file contains helper functions for the push T environment.
"""

import collections
import cv2
import dill
import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch

from gymnasium import spaces

from diffusion_policy.workspace.base_workspace import BaseWorkspace

# from imitation.rewards.reward_nets import BasicRewardNet
# from imitation.util.networks import RunningNorm


class Plotter:
    def __init__(
        self,
        plot_name="plot_0",
        num_channels=1,
        fig_size=[6, 4],
        y_label="y_label",
        x_label="Frames",
        channel_labels=None,
        show_legend=False,
    ):
        if channel_labels:
            assert len(channel_labels) == num_channels, (
                "The number of labels should be " "the same as channels."
            )
        else:
            channel_labels = [f"ch{i}" for i in range(num_channels)]
        self.num_channels = num_channels
        self.channel_labels = channel_labels
        self.show_legend = show_legend

        self.x_label = x_label
        self.y_label = y_label
        fig = plt.figure(num=plot_name, figsize=fig_size)
        self.ax = fig.add_subplot(1, 1, 1)
        self._update_labels()
        plt.ion()
        plt.show(block=False)
        self._init_data_buffer()

    def reset(self):
        self._init_data_buffer()

    def _init_data_buffer(self):
        # Create data buffer.
        self.deque_data = []
        BUFFER_SIZE = 1000
        for ch_idx in range(self.num_channels):
            self.deque_data.append(collections.deque(-np.ones(BUFFER_SIZE)))
        self.deque_time = collections.deque(np.zeros(BUFFER_SIZE))

    def _update_labels(self):
        self.ax.set_xlabel(self.x_label, fontsize=10)
        self.ax.set_ylabel(self.y_label, fontsize=10)
        if self.show_legend:
            self.ax.legend()

    def _update_plot(self, t, data):

        self.deque_time.popleft()
        self.deque_time.append(t)

        self.ax.cla()
        for ch_idx in range(self.num_channels):
            self.deque_data[ch_idx].popleft()
            self.deque_data[ch_idx].append(data[ch_idx])
            self.ax.plot(
                self.deque_time,
                self.deque_data[ch_idx],
                label=self.channel_labels[ch_idx],
            )
        self._update_labels()
        plt.gcf().canvas.draw_idle()
        plt.gcf().canvas.start_event_loop(1e-12)


def visualize(im, title="", dt_ms=50):
    """Visualize the environment image."""
    # Enlarge the images to enhance visualization.
    im = cv2.resize(im, (0, 0), fx=5, fy=5)
    # Show and wait.
    cv2.imshow(title, im)
    cv2.waitKey(dt_ms)


def visualize_two_images(im_base, im_test, title="", dt_ms=50):
    """Visualize the environment image."""
    # Enlarge the images to enhance visualization.
    im_base = cv2.resize(im_base, (0, 0), fx=5, fy=5)
    im_test = cv2.resize(im_test, (0, 0), fx=5, fy=5)
    # Concatenate the images horizontally.
    im_hstack = np.hstack((im_base, im_test))
    # Show and wait.
    cv2.imshow(title, im_hstack)
    cv2.waitKey(dt_ms)


def rlfh_reward_model(checkpoint_path):
    reward_net = build_reward_net()
    reward_net.load_state_dict(torch.load(checkpoint_path))
    return reward_net


def build_reward_net(render_size=96):
    observation_space = spaces.Box(
        low=0, high=1, shape=(3, render_size, render_size), dtype=np.float32
    )
    action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)

    reward_net = BasicRewardNet(
        observation_space, action_space, normalize_input_layer=RunningNorm
    )
    return reward_net


def load_dp_policy(checkpoint, device):
    payload = torch.load(open(checkpoint, "rb"), pickle_module=dill)
    cfg = payload["cfg"]
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model
    device = torch.device(device)
    policy.to(device)
    policy.eval()
    return policy, cfg


def extract_features_for_ot_calculation(
    r_env, img, agent_pos, action, feature_type, device
):
    # Extract the features for a single data point.
    img = img.reshape((1,) + img.shape)
    normalized_img = np.transpose(img / 255, (0, 3, 1, 2))
    agent_pos = agent_pos.reshape((1, -1))
    action = np.float32(action).reshape((1, -1))
    obs_dict = {"image": normalized_img, "agent_pos": agent_pos}
    enc_np = r_env._encode_observation(obs_dict, add_first_dim=False)
    residual_obs = r_env._add_normalized_base_action(enc_np, action)
    encodings = residual_obs[:, 2:66]

    if feature_type == "encoding":
        features = torch.tensor(encodings).to(device)
    elif feature_type == "image":
        img_tmp = torch.tensor(normalized_img).to(device)
        img_tmp = torch.flatten(img_tmp)
        features = img_tmp.unsqueeze(0)
    return features


def extract_features_from_env_demo(demo, feature_type, device):
    encondings = torch.tensor(demo["observation"][:, 2:66]).unsqueeze(0).to(device)
    img_tmp = torch.tensor(demo["image"]).to(device)
    img_tmp = torch.flatten(img_tmp, start_dim=1)
    target_im_vectors = img_tmp.unsqueeze(0)

    if feature_type == "encoding":
        features = encondings[0]
    elif feature_type == "image":
        features = target_im_vectors[0]
    return features


def convert_demos_to_dataset(env, rl_config):
    """
    Convert demonstrations, which are specified by demo_path and processed in the
    environment constructor to a dataset for offline RL training.
    """
    # Get the observation and action dimensionality.
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    # Initialize the dataset.
    dataset = {
        "act": np.empty((0, act_dim)),
        "obs": np.empty((0, obs_dim)),
        "next_obs": np.empty((0, obs_dim)),
        "rew": np.empty((0)),
        "done": np.empty((0)),
    }
    print(f"Concatenating the data from {len(env.demo)} episodes...")
    for demo in env.demo:
        # Get the rewards based on the reward type.
        if rl_config["reward_type"] == "keypoints":
            rewards = demo["keypoint_reward"]
        elif rl_config["reward_type"] == "coverage":
            rewards = demo["coverage_reward"]
        else:
            raise NotImplementedError(
                f"Reward type {rl_config['reward_type']} not implemented."
            )
        dataset["rew"] = np.append(dataset["rew"], rewards)
        # Add observations.
        dataset["obs"] = np.vstack((dataset["obs"], demo["observation"]))
        # Create next observations by shifting the observations by 1 time step and
        # repeating the last element.
        next_obs = np.vstack((demo["observation"][1:], demo["observation"][-1]))
        dataset["next_obs"] = np.vstack((dataset["next_obs"], next_obs))
        # Add actions.
        dataset["act"] = np.vstack((dataset["act"], demo["normalized_residual_action"]))
        # Create the dones artificially and add to the dataset.
        dones = np.zeros(len(demo["observation"]))
        dones[-1] = 1
        dataset["done"] = np.append(dataset["done"], dones)
    # Make sure the data makes sense.
    assert np.sum(dataset["done"]) == len(env.demo)
    assert dataset["obs"].shape == dataset["next_obs"].shape
    assert dataset["act"].shape[0] == dataset["obs"].shape[0]
    assert dataset["act"].shape[0] == dataset["rew"].shape[0]
    # Return the dataset.
    return dataset
