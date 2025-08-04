import collections
import copy
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from matplotlib.pyplot import cm
from pymunk.vec2d import Vec2d

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.env.pusht.pusht_image_env import PushTImageEnv
from diffusion_policy.policy.base_image_policy import BaseImagePolicy


class PushTImageResidualEnv(gym.Env):
    # Gymnasium wrapper to the PushTImageResidualGymEnv
    def __init__(self, *args, **kwargs):
        self.env = PushTImageResidualGymEnv(*args, **kwargs)
        self.metadata = self.env.metadata

    def set_goal_config(self, *args, **kwargs):
        return self.env.set_goal_config(*args, **kwargs)

    def step(self, action):
        return self.env.step(action)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self.env.reset(seed)

    def render(self):
        return self.env.render()

    def sample_base_policy(self, observation):
        return self.env.sample_base_policy(observation)

    def encode_observation(
        self, obs_dict_np, add_first_dim=False, is_single_step=False
    ):
        return self.env.encode_observation(obs_dict_np, add_first_dim, is_single_step)

    def format_observation(self, obs_dict_np, add_first_dim=True):
        return self.env.format_observation(obs_dict_np, add_first_dim)

    def add_normalized_base_action(self, enc_np, base_action):
        return self.env.add_normalized_base_action(enc_np, base_action)

    def get_obs_from_deque(self):
        return self.env.get_obs_from_deque()

    def find_nearest_neighbor(self, res_action):
        return self.env._find_nearest_neighbor(res_action)

    @property
    def success_termination(self):
        return self.env.success_termination

    @property
    def discrete_action_zero(self):
        return self.env.discrete_action_zero

    @property
    def device(self):
        return self.env.device

    @property
    def ot_config(self):
        return self.env.ot_config

    @property
    def demo(self):
        return self.env.demo

    @property
    def reward_type(self):
        return self.env.reward_type

    @property
    def residual_obs(self):
        return self.env.residual_obs

    @property
    def render_mode(self):
        return self.env.render_mode

    @render_mode.setter
    def render_mode(self, value):
        self.env.render_mode = value

    @property
    def success_threshold(self):
        return self.env.success_threshold

    @success_threshold.setter
    def success_threshold(self, value):
        self.env.success_threshold = value

    @property
    def action_space(self):
        return self.env.action_space

    @action_space.setter
    def action_space(self, value):
        self.env.action_space = value

    @property
    def observation_space(self):
        return self.env.observation_space

    @observation_space.setter
    def observation_space(self, value):
        self.env.observation_space = value

    @property
    def robot_init_x_range(self):
        return self.env.robot_init_x_range

    @robot_init_x_range.setter
    def robot_init_x_range(self, value):
        self.env.robot_init_x_range = value

    @property
    def robot_init_y_range(self):
        return self.env.robot_init_y_range

    @robot_init_y_range.setter
    def robot_init_y_range(self, value):
        self.env.robot_init_y_range = value

    @property
    def object_init_x_range(self):
        return self.env.object_init_x_range

    @object_init_x_range.setter
    def object_init_x_range(self, value):
        self.env.object_init_x_range = value

    @property
    def object_init_y_range(self):
        return self.env.object_init_y_range

    @object_init_y_range.setter
    def object_init_y_range(self, value):
        self.env.object_init_y_range = value

    @property
    def object_init_angle_default(self):
        return self.env.object_init_angle_default

    @object_init_angle_default.setter
    def object_init_angle_default(self, value):
        self.env.object_init_angle_default = value

    @property
    def object_init_angle_range(self):
        return self.env.object_init_angle_range

    @object_init_angle_range.setter
    def object_init_angle_range(self, value):
        self.env.object_init_angle_range = value

    @property
    def _goal_pose(self):
        return self.env._goal_pose

    @_goal_pose.setter
    def _goal_pose(self, value):
        self.env._goal_pose = value

    @property
    def symmetric_batch(self):
        return self.env.symmetric_batch

    @symmetric_batch.setter
    def symmetric_batch(self, value):
        self.env.symmetric_batch = value

    @property
    def base_action_space(self):
        return self.env.base_action_space

    @property
    def action_mag(self):
        return self.env.action_mag

    @property
    def obs_deque(self):
        return self.env.obs_deque

    @obs_deque.setter
    def obs_deque(self, value):
        self.env.obs_deque = value

    @property
    def render_size(self):
        return self.env.render_size

    @property
    def n_obs_steps(self):
        return self.env.n_obs_steps

    @property
    def n_act_steps(self):
        return self.env.n_act_steps


class PushTImageResidualGymEnv(PushTImageEnv):
    # This is a Gym environment class since inherist from GymEmv but has the
    # methods compatible with Gymnasium API

    def __init__(
        self,
        config,
        base_policy: BaseImagePolicy,
        success_threshold=0.75,
        demo_path=None,
        num_demos=1,
        ot_config=None,
        reward_type="coverage",
        reward_scale=1.0,
        robot_init_x_range=[50, 450],
        robot_init_y_range=[50, 450],
        object_init_x_range=[100, 400],
        object_init_y_range=[100, 400],
        object_init_angle_default=0,
        object_init_angle_range=np.pi,
        goal_pose=[256, 256, np.pi / 4],
        residual_action_mag=16,
        success_bonus=0,
        success_termination=False,
        episode_length=None,
        # Whether to remove demos with excessive residual actions.
        remove_divergent_demos=True,
        # Whether to balance prior/new experience when sampling in RL.
        symmetric_batch=None,
        # Debug flags.
        visualize_demo_rewards=False,
        visualize_act_deviation=False,
        residual_observation="encoding",
        use_discrete_actions=False,
    ):
        # Initialize the base environment.
        super().__init__(success_threshold=success_threshold)
        # Take metadata from the base env. Note that the naming is adapted to match Gymnasium.
        # This might still raise warnings since the metadata of the base env is Gym compatible.
        base_metadata = self.metadata
        self.metadata = {}
        self.metadata["render_modes"] = base_metadata["render.modes"]
        self.metadata["render_fps"] = base_metadata["video.frames_per_second"]
        self.render_mode = "rgb_array"
        # Initialize the base policy.
        self.base_policy = base_policy
        self.base_policy.eval()
        # Set the device.
        self.device = self.base_policy.device
        # Set the config params.
        self.n_obs_steps = config.n_obs_steps
        self.n_act_steps = config.n_action_steps
        # Copy the base action space.
        self.base_action_space = copy.copy(self.action_space)
        # Define the magnitude limit for the residual action.
        self.action_mag = residual_action_mag
        # Define the action space to be normalized relative agent pose change.
        self.use_discrete_actions = use_discrete_actions
        if not self.use_discrete_actions:
            self.action_space = gym.spaces.Box(
                low=-1, high=1, shape=(2,), dtype=np.float32
            )
        else:
            posible_actions = [-1, -0.5, 0, 0.5, 1]
            self.discrete_actions = {}
            i = 0
            for action_x in posible_actions:
                for action_y in posible_actions:
                    self.discrete_actions[i] = np.array([action_x, action_y])
                    if action_x == 0 and action_y == 0:
                        self.discrete_action_zero = i
                    i += 1
            self.action_space = gym.spaces.Discrete(len(self.discrete_actions.keys()))
        # Define the observation space to be the latent space and the normalized
        # base actions.
        latent_dim = self.base_policy.obs_encoder.output_shape()[0]
        self.residual_observation = residual_observation
        if self.residual_observation == "encoding":
            obs_dim = latent_dim + 2
        elif self.residual_observation == "pose":
            obs_dim = 7  # 2 for block position, 1 for block angle, 2 for agent position, 2 for base action
        else:
            raise NotImplementedError(
                f"Unsupported observation type: {self.residual_observation}."
            )
        self.observation_space = gym.spaces.Box(
            low=-1.05, high=1.05, shape=(obs_dim,), dtype=np.float32
        )
        # Get the reward type and initial conditions.
        self.reward_type = reward_type
        self.reward_scale = reward_scale
        self.robot_init_x_range = robot_init_x_range
        self.robot_init_y_range = robot_init_y_range
        self.object_init_x_range = object_init_x_range
        self.object_init_y_range = object_init_y_range
        self.object_init_angle_default = object_init_angle_default
        self.object_init_angle_range = object_init_angle_range
        self._goal_pose = np.array(goal_pose)
        # Get the success conditions.
        self.success_bonus = success_bonus
        self.success_termination = success_termination
        # Get the episode length and truncation condition.
        self.episode_length = episode_length
        # Load the demonstrations.
        self.demo = None
        self.ot_config = ot_config
        self.remove_divergent_demos = remove_divergent_demos
        self.symmetric_batch = symmetric_batch
        self.visualize_demo_rewards = visualize_demo_rewards
        self.visualize_act_deviation = visualize_act_deviation
        if demo_path:
            self.demo = self.parse_demos(demo_path, num_demos)

    def parse_demos(self, demo_path, num_demos=None):
        """
        Extract the relevant information from the replay buffer specified by demo_path.
        """
        demo = []
        # Set the keys to be extracted.
        self.demo_buffer = ReplayBuffer.copy_from_path(
            demo_path, keys=["img", "state", "action"]
        )
        # Determine the number of demos to be extracted.
        if num_demos is None:
            num_demos = self.demo_buffer.n_episodes
        assert num_demos <= self.demo_buffer.n_episodes, "Not enough demos"
        print(
            f"Loading {num_demos}/{self.demo_buffer.n_episodes} demos from {demo_path}"
        )
        # Reset the env to initialize the block objects.
        self.reset(seed=0)
        # Set up for debug visualization.
        if self.visualize_demo_rewards:
            self.fig, self.axs = plt.subplots(2, 1)
        if self.visualize_act_deviation:
            plt.figure("Action Deviation")
            self.cmap = iter(cm.jet(np.linspace(0, 1, num_demos)))
        # Initalize the average action error per demo.
        self.avg_action_error_per_demo = np.empty((num_demos, self.n_act_steps))
        # Iterate over the demos.
        for ep_id in range(num_demos):
            # Process the episode.
            episode_info = self._process_episode(ep_id)
            # Add to the list of demos.
            if episode_info is not None:
                demo.append(episode_info)
            else:
                print(f"\tRemoving Episode {ep_id} from the OT config.")
                # Drop the last element in the demo indices.
                # TODO(aykut): This assumes the demos don't have unique IDs. We can
                # improve this by making the demos a dict with IDs as the key.
                self.ot_config["demo_indices"].pop()
                # Check the percentage of demos removed.
                if len(self.ot_config["demo_indices"]) / num_demos < 0.5:
                    print("More than 50% of demos removed. Exiting...")
                    print("Consider increasing the residual action magnitude.\n")
                    raise ValueError("Too many demos removed.")
        # Wait for user prompt if debugging.
        if self.visualize_demo_rewards or self.visualize_act_deviation:
            plt.figure("Action Deviation")
            plt.plot(
                np.mean(self.avg_action_error_per_demo, axis=0),
                "x",
                label="Mean",
            )
            plt.legend()
            plt.show(block=False)
            input("Press Enter to continue...")
        # Return the demos.
        return demo

    def _find_nearest_neighbor(self, res_action):
        """
        Find the nearest neighbor of a continuous action in the discrete action space.
        """
        min_distance = float("inf")
        nearest_key = None

        for key, value in self.discrete_actions.items():
            distance = np.sum((value * self.action_mag - res_action) ** 2)
            if distance < min_distance:
                min_distance = distance
                nearest_key = key

        return nearest_key

    def _process_episode(self, ep_id):
        """
        Process the demo buffer to extract the relevant information for the episode.
        """
        # Get the start and stop indices for the episode.
        start, stop = (
            self.demo_buffer.get_episode_slice(ep_id).start,
            self.demo_buffer.get_episode_slice(ep_id).stop,
        )
        # Get the image and action data.
        image = self.demo_buffer["img"][start:stop]
        action = self.demo_buffer["action"][start:stop]
        # Normalize and rearrange the image to match the desired format.
        normalized_image = np.transpose(image / 255, (0, 3, 1, 2))
        # Get the agent and block poses for reward processing.
        agent_pos = self.demo_buffer["state"][start:stop, :2]  # in pixels
        block_pos = self.demo_buffer["state"][start:stop, 2:4]  # in pixels
        block_rot = self.demo_buffer["state"][start:stop, 4]  # in radians
        # Initialize the reward lists.
        coverage_reward = np.empty(stop - start)
        keypoint_reward = np.empty(stop - start)
        # Initialize residual action-related parameters.
        act_idx = -1
        norm_res_action = np.empty((stop - start, 2))
        discrete_action_key = np.empty((stop - start, 1))
        base_actions = np.zeros_like(action)
        # Process the rewards across the episode.
        for t_step in range(stop - start):
            # Form the observation for the base policy.
            obs = {
                "image": normalized_image[t_step],
                "agent_pos": agent_pos[t_step],
                "block_pos": block_pos[t_step],
                "block_rot": block_rot[t_step],
            }
            if t_step == 0:
                self.obs_deque = collections.deque(
                    [obs] * self.n_obs_steps, maxlen=self.n_obs_steps
                )
            else:
                self.obs_deque.append(obs)
            obs_dict_np = self.get_obs_from_deque()
            obs_dict = self.format_observation(obs_dict_np)
            # Sample an action horizon from the base policy.
            if act_idx < 0 or act_idx >= self.n_act_steps:
                action_horizon = self.sample_base_policy(obs_dict)
                act_idx = 0
            base_action = action_horizon[0][act_idx]  # in pixels
            # Calculate the normalized residual action.
            res_action = action[t_step] - base_action
            norm_res_action[t_step, :] = res_action / self.action_mag
            base_actions[t_step] = base_action
            if self.use_discrete_actions:
                discrete_action_key[t_step] = self._find_nearest_neighbor(res_action)
            # Skip the episode if the residual limits are violated.
            if np.any(np.abs(norm_res_action[t_step]) > 1):
                print(f"Residual exceeds the limit at Ep. {ep_id} step: {t_step}")
                if self.remove_divergent_demos:
                    return None
            # Increment the action index.
            act_idx += 1
            # Set the block position and angle.
            self.block.position = Vec2d(block_pos[t_step][0], block_pos[t_step][1])
            self.block.angle = block_rot[t_step]
            # Get the info for the keypoint reward.
            info = self._get_info()
            # Compute the coverage and keypoint rewards.
            coverage_rew_t, coverage_t = self.calc_coverage_reward()
            keypoint_rew_t = self.calc_keypoint_reward(
                tee_pos=info["block_pose"],
                goal_pos=info["goal_pose"],
            )
            # Apply the success bonus.
            if coverage_t > self.success_threshold:
                coverage_rew_t += self.success_bonus
                keypoint_rew_t += self.success_bonus
                # If using success termination, scale the last reward by the number of
                # time steps left in the episode.
                if t_step < self.episode_length and self.success_termination:
                    coverage_rew_t = coverage_rew_t * (self.episode_length - t_step)
                    keypoint_rew_t = keypoint_rew_t * (self.episode_length - t_step)
            coverage_reward[t_step] = coverage_rew_t
            keypoint_reward[t_step] = keypoint_rew_t
            # Plots for debugging.
            if self.visualize_demo_rewards:
                self.axs[0].cla()
                self.axs[1].cla()
                self.axs[0].imshow(image[t_step])
                self.axs[1].plot(coverage_reward, label="coverage")
                self.axs[1].plot(keypoint_reward, label="keypoint")
                self.axs[1].legend()
                self.fig.suptitle(f"Episode: {ep_id}, step: {t_step}")
                plt.show(block=False)
                plt.pause(0.1)
                if t_step == stop - start - 1:
                    input("Press Enter to continue...")
        # Evaluate the action quality across the action horizon.
        avg_action_error = np.empty(self.n_act_steps)
        if self.visualize_act_deviation:
            print(f"Avg. action deviation across the horizon in Episode {ep_id}:")
        for act_idx in range(self.n_act_steps):
            avg_action_error[act_idx] = np.mean(
                np.max(np.abs(norm_res_action[act_idx :: self.n_act_steps]), axis=1)
            )
            if self.visualize_act_deviation:
                print(f"\t{act_idx}: {avg_action_error[act_idx]}")
        self.avg_action_error_per_demo[ep_id] = avg_action_error
        if self.visualize_act_deviation:
            plt.figure("Action Deviation")
            c = next(self.cmap)
            plt.plot(avg_action_error, ".", c=c, label=f"E{ep_id}")
            plt.xlabel("Action index within the horizon")
            plt.ylabel("Avg. max. deviation")
            plt.title("Avg. max. deviation across the action horizon")
            plt.legend()
            plt.grid(visible=True)
            plt.show(block=False)
        # Make sure the residual actions are bounded by [-1, 1].
        assert np.all(np.abs(norm_res_action) <= 1), "Residuals exceed the limit"

        # Create observation dict.
        if self.residual_observation == "encoding":
            obs_dict = {"image": normalized_image, "agent_pos": agent_pos}
        elif self.residual_observation == "pose":
            obs_dict = {
                "image": normalized_image,
                "agent_pos": agent_pos,
                "block_pos": block_pos,
                "block_rot": block_rot,
            }
        else:
            raise NotImplementedError(
                f"Unsupported observation type: {self.residual_observation}."
            )

        # Encode observations.
        obs_np = self.encode_observation(obs_dict, add_first_dim=False)

        # Add normalized base actions to form the residual observation.
        residual_obs = self.add_normalized_base_action(obs_np, base_actions)

        # Return the info for the processed episode.
        if not self.use_discrete_actions:
            return {
                "image": obs_dict["image"],
                "agent_pos": obs_dict["agent_pos"],
                "observation": residual_obs,
                "normalized_residual_action": norm_res_action,
                "coverage_reward": coverage_reward,
                "keypoint_reward": keypoint_reward,
            }
        else:
            return {
                "image": obs_dict["image"],
                "agent_pos": obs_dict["agent_pos"],
                "observation": residual_obs,
                "discrete_residual_action": discrete_action_key,
                "coverage_reward": coverage_reward,
                "keypoint_reward": keypoint_reward,
            }

    def sample_base_policy(self, observation):
        """Evaluate the base policy to generate an action horizon."""
        with torch.no_grad():
            action_dict = self.base_policy.predict_action(observation)
        np_action_dict = dict_apply(action_dict, lambda x: x.detach().to("cpu").numpy())
        return np_action_dict["action"]

    def get_obs_from_deque(self):
        """Combine the dicts in the observation deque."""
        images = np.stack([x["image"] for x in self.obs_deque])
        agent_poses = np.stack([x["agent_pos"] for x in self.obs_deque])
        obs_dict_np = {"image": images, "agent_pos": agent_poses}
        return obs_dict_np

    def format_observation(self, obs_dict_np, add_first_dim=True):
        """Convert a numpy observation dict to the diffusion policy format."""
        obs_dict = dict_apply(
            obs_dict_np, lambda x: torch.from_numpy(x).to(device=self.device)
        )
        if add_first_dim:
            obs_dict = dict_apply(obs_dict, lambda x: x.unsqueeze(0))
        return obs_dict

    def encode_observation(self, obs_dict_np, add_first_dim=True, is_single_step=False):
        """
        Encode a raw observation.
        When residual_observation is "encoding", the observation is encoded using the
        observation encoder of the base policy.
        When residual_observation is "pose", the observation is normalized and
        concatenated.
        step: bool, whether the observation is from a single step or a batch.
        """
        # Format the observation.
        obs_dict = self.format_observation(obs_dict_np, add_first_dim)
        if self.residual_observation == "encoding":
            # Normalize.
            normalized_obs_dict = self.base_policy.normalizer.normalize(obs_dict)
            # Encode and return.
            with torch.no_grad():
                enc = self.base_policy.obs_encoder(normalized_obs_dict)
                enc_np = enc.cpu().numpy()
        elif self.residual_observation == "pose":
            if is_single_step:
                obs_ = [
                    self.block.position[0] / self.window_size,
                    self.block.position[1] / self.window_size,
                    self.block.angle / (np.pi * 2),
                    self.agent.position[0] / self.window_size,
                    self.agent.position[1] / self.window_size,
                ]
            else:
                obs_ = [
                    obs_dict["block_pos"][:, 0] / self.window_size,
                    obs_dict["block_pos"][:, 1] / self.window_size,
                    obs_dict["block_rot"] / (np.pi * 2),
                    obs_dict["agent_pos"][:, 0] / self.window_size,
                    obs_dict["agent_pos"][:, 1] / self.window_size,
                ]
            obs = []
            for idx, o in enumerate(obs_):
                obs.append(
                    (
                        (o - self.observation_space.low[idx])
                        / (
                            self.observation_space.high[idx]
                            - self.observation_space.low[idx]
                        )
                        - 0.5
                    )
                    * 2
                )
            if is_single_step:
                enc_np = np.array(obs).T
            else:
                enc_np = torch.zeros((len(obs[0]), len(obs)))
                for idx, o in enumerate(obs):
                    enc_np[:, idx] = o
                enc_np = enc_np.cpu().numpy()
        return enc_np

    def add_normalized_base_action(self, enc_np, base_action):
        """Add the normalized base action to the residual observation."""
        normalized_base_action = (
            (base_action - self.base_action_space.low)
            / (self.base_action_space.high - self.base_action_space.low)
            - 0.5
        ) * 2
        residual_obs = np.hstack((enc_np, normalized_base_action))
        return residual_obs

    def step(self, action):
        # Format the observation.
        obs_dict_np = self.get_obs_from_deque()
        obs_dict = self.format_observation(obs_dict_np)

        # Sample an action horizon from the base policy.
        if self.act_idx < 0 or self.act_idx >= self.n_act_steps:
            self.action_horizon = self.sample_base_policy(obs_dict)
            self.act_idx = 0
        # Select the base action from the horizon.
        base_action = self.action_horizon[0][self.act_idx]
        # Increment the action index.
        self.act_idx += 1

        # Combine the base and residual actions.
        if not self.use_discrete_actions:
            combined_action = base_action + self.action_mag * action
        else:
            combined_action = (
                base_action + self.action_mag * self.discrete_actions[action]
            )
        # Bound the resulting action by the base action space limits.
        combined_action = np.clip(
            combined_action,
            self.base_action_space.low,
            self.base_action_space.high,
        )

        # Apply the combined action.
        obs, reward, done, info = super().step(combined_action)
        # Update the observation queue.
        self.obs_deque.append(obs)

        # Normalize the base action and add to the residual observation.
        if self.residual_observation == "encoding":
            # Encode the observation.
            obs_np = self.encode_observation(obs, is_single_step=True)[0]
        elif self.residual_observation == "pose":
            obs_np = self.encode_observation(obs, is_single_step=True)
        else:
            raise NotImplementedError(
                f"Unsupported observation type: {self.residual_observation}."
            )
        self.residual_obs = self.add_normalized_base_action(obs_np, base_action).astype(
            np.float32
        )

        # Log the success.
        info["is_success"] = done

        # Determine the termination.
        if not self.success_termination:
            terminated = False
        else:
            terminated = copy.copy(done)

        # Determine the truncation.
        truncated = False
        if self.episode_length is not None:
            truncated = True if self.episode_steps >= self.episode_length - 1 else False

        # Count the number of episode steps.
        self.episode_steps += 1

        return self.residual_obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        # Set the seed using the custom seed-setting mechanism.
        super().seed(seed)
        # Reset the episode step counter.
        self.episode_steps = 0
        # Reset the index to select the base action from the horizon.
        self.act_idx = -1
        # Reset the base policy.
        self.base_policy.reset()
        # Initialize the observation queue.
        obs, info = super().reset()
        self.obs_deque = collections.deque(
            [obs] * self.n_obs_steps, maxlen=self.n_obs_steps
        )
        # Encode the observation.
        if self.residual_observation == "encoding":
            obs_np = self.encode_observation(obs, is_single_step=True)[0]
        elif self.residual_observation == "pose":
            obs_np = self.encode_observation(obs, is_single_step=True)
        else:
            raise NotImplementedError(
                f"Unsupported observation type: {self.residual_observation}."
            )
        # Get the initial base action.
        obs_dict_np = self.get_obs_from_deque()
        obs_dict = self.format_observation(obs_dict_np)
        base_action_horizon = self.sample_base_policy(obs_dict)
        base_action = base_action_horizon[0][0]
        # Combine them to form the initial residual observation.
        if (
            self.residual_observation == "encoding"
            or self.residual_observation == "pose"
        ):
            self.residual_obs = self.add_normalized_base_action(
                obs_np, base_action
            ).astype(np.float32)
        else:
            raise NotImplementedError(
                f"Unsupported observation type: {self.residual_observation}."
            )
        # Add success info.
        info["is_success"] = False
        # Return the residual observation and the info.
        return self.residual_obs, info

    def render(self):
        return super().render(self.render_mode)
