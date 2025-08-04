"""
A toy example to test the CQL algorithm from Tianshou on the Pendulum-v1 environment.

The current version of Tianshou (SHA: 669f60580aae69e19e704adf7d8d2b6b0ac6878a)
requires python>=3.11. Hence, to use this, you need to create a new conda environment
with python>=3.11. Then, install the tianshou package in the new environment via:
`pip install git+https://github.com/thu-ml/tianshou.git@master --upgrade`
"""
import copy

import gymnasium as gym
import numpy as np
import torch

from tianshou.data import Collector, CollectStats, ReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.policy import CQLPolicy
from tianshou.trainer import OfflineTrainer
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ActorProb, Critic
from tianshou.utils.space_info import SpaceInfo


TASK = "Pendulum-v1"
ALPHA_LR = 1e-4
AUTO_ALPHA = True
ACTOR_LR = 1e-4
CRITIC_LR = 3e-4
NET_ARCH = [256, 256]
NUM_EVALS = 10
DEVICE = "cuda:0"

# Create the environment.
env = gym.make(TASK)
# Set the maximum number of time steps in an episode.
env._max_episode_steps = 50

# Get the space info.
space_info = SpaceInfo.from_env(env)
state_shape = space_info.observation_info.obs_shape
action_shape = space_info.action_info.action_shape
action_dim = space_info.action_info.action_dim
obs_dim = space_info.observation_info.obs_dim
max_action = space_info.action_info.max_action
min_action = space_info.action_info.min_action

# Generate prior data.
NUM_EPISODES = 2
prior_act = np.empty((0, action_dim))
prior_obs = np.empty((0, obs_dim))
prior_next_obs = np.empty((0, obs_dim))
prior_rew = np.empty((0))
prior_done = np.empty((0))
prior_info = np.empty((0))
num_episodes = 0
obs, _ = env.reset(seed=0)
while num_episodes <= NUM_EPISODES - 1:
    act = env.action_space.sample()
    next_obs, rew, terminate, truncate, info = env.step(act)
    done = 1 if (terminate or truncate) else 0
    prior_act = np.vstack((prior_act, act))
    prior_obs = np.vstack((prior_obs, obs))
    prior_next_obs = np.vstack((prior_next_obs, next_obs))
    prior_rew = np.append(prior_rew, rew)
    prior_done = np.append(prior_done, done)
    prior_info = np.append(prior_info, info)
    # Update the previous observation.
    obs = copy.copy(next_obs)
    # Reset the environment if the episode is done.
    if done:
        num_episodes += 1
        obs, _ = env.reset(seed=num_episodes)
# Create the replay buffer.
replay_buffer = ReplayBuffer.from_data(
            obs=prior_obs,
            act=prior_act,
            rew=prior_rew,
            done=prior_done,
            obs_next=prior_next_obs,
            terminated=prior_done,
            truncated=np.zeros(prior_done.shape),
)

# Create the actor.
net_a = Net(
    state_shape=state_shape,
    action_shape=action_shape,
    hidden_sizes=NET_ARCH,
    device=DEVICE,
)
actor = ActorProb(
    net_a,
    action_shape=action_shape,
    device=DEVICE,
    unbounded=True,
    conditioned_sigma=True,
).to(DEVICE)
actor_optim = torch.optim.Adam(actor.parameters(), lr=ACTOR_LR)

# Create the critics.
net_c1 = Net(
    state_shape=state_shape,
    action_shape=action_shape,
    hidden_sizes=NET_ARCH,
    concat=True,
    device=DEVICE,
)
net_c2 = Net(
    state_shape=state_shape,
    action_shape=action_shape,
    hidden_sizes=NET_ARCH,
    concat=True,
    device=DEVICE,
)
critic = Critic(net_c1, device=DEVICE).to(DEVICE)
critic_optim = torch.optim.Adam(critic.parameters(), lr=CRITIC_LR)
critic2 = Critic(net_c2, device=DEVICE).to(DEVICE)
critic2_optim = torch.optim.Adam(critic2.parameters(), lr=CRITIC_LR)

# Set the alpha automatically.
if AUTO_ALPHA:
    target_entropy = -action_dim
    log_alpha = torch.zeros(1, requires_grad=True, device=DEVICE)
    alpha_optim = torch.optim.Adam([log_alpha], lr=ALPHA_LR)
    alpha = (target_entropy, log_alpha, alpha_optim)
else:
    alpha = 0.2

# Create the policy.
policy = CQLPolicy(
        actor=actor,
        actor_optim=actor_optim,
        critic=critic,
        critic_optim=critic_optim,
        critic2=critic2,
        critic2_optim=critic2_optim,
        # action space
        action_space=env.action_space,
        min_action=min_action,
        max_action=max_action,
        # CQL seems to perform better without action scaling
        # TODO: investigate why
        action_scaling=False,
        # regularization params
        alpha=alpha,
        # device
        device=DEVICE,
)

# Evaluation.
test_envs = SubprocVectorEnv([lambda: gym.make(TASK) for _ in range(NUM_EVALS)])
test_collector = Collector[CollectStats](policy, test_envs)

# Train the policy.
result = OfflineTrainer(
    policy=policy,
    buffer=replay_buffer,
    test_collector=test_collector,
    max_epoch=10,
    step_per_epoch=10,
    episode_per_test=NUM_EVALS,
    batch_size=256,
).run()
