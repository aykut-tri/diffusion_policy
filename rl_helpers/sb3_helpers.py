"""
This file contains custom callbacks for stable-baselines3.
"""

from stable_baselines3.common.callbacks import (
    BaseCallback,
    DummyVecEnv,
    EventCallback,
)
from diffusion_policy.common.replay_buffer import ReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import VecEnv, sync_envs_normalization
from typing import Any, Dict, List, Optional, Union
import os
import collections
import warnings
from stable_baselines3.common.evaluation import evaluate_policy
import wandb
import pathlib
import torch
import numpy as np
import matplotlib.pyplot as plt
import stable_baselines3.common.optimal_transport_utils as ot_utils
import gymnasium as gym
import cv2
from stable_baselines3 import DDPG, SAC, TD3
from scipy.stats import spearmanr, kendalltau


class ModelControlCallback(BaseCallback):
    """
    A custom callback for controlling the
    policy network.
    """

    def __init__(
        self,
        net_arch_actor,
        zero_last_layer_actor=False,
        steps_for_actor_freeze=None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.zero_last_layer_actor = zero_last_layer_actor
        self.steps_for_actor_freeze = steps_for_actor_freeze
        self.net_arch_actor = net_arch_actor

    def _on_training_start(self) -> None:
        """
        This method is called before the first rollout starts.
        """
        # get actor networks
        n_hidden = len(self.net_arch_actor)
        if isinstance(self.model, TD3) or isinstance(self.model, DDPG):
            self.actor_nets = [self.model.actor, self.model.actor_target]
            # Add 2 to the number of hidden layers to account for initial and final layer.
            preffix = f"{n_hidden+2}."
        elif isinstance(self.model, SAC):
            self.actor_nets = [self.model.actor]
            preffix = ""
        else:
            raise ValueError("algo not supported")

        if self.zero_last_layer_actor:
            # zero last layer of the actor
            for net in self.actor_nets:
                state_dict = net.mu.state_dict()
                last_layer_weights = state_dict[f"{preffix}weight"]
                last_layer_bias = state_dict[f"{preffix}bias"]
                # The weights are initialized to ZERO_TOLERANCE instead of zero
                # to allow gradients to backpropate.
                ZERO_TOLERANCE = 1e-4
                state_dict[f"{preffix}weight"] = ZERO_TOLERANCE * torch.ones(
                    last_layer_weights.shape, device=last_layer_weights.device
                )
                state_dict[f"{preffix}bias"] = ZERO_TOLERANCE * torch.ones(
                    last_layer_bias.shape, device=last_layer_bias.device
                )
                net.mu.load_state_dict(state_dict)
                print(f"Zeroed last layers weight and bias of {net.__doc__[5:40]}")

        if self.steps_for_actor_freeze is not None:
            # freeze actor
            for net in self.actor_nets:
                net.requires_grad_(False)
                net.set_training_mode(False)
                print(f"Frozen net {net.__doc__[5:40]}")
            self.was_unfrozen = False
        return True

    def _on_rollout_start(self) -> None:
        """
        A rollout is the collection of environment interaction
        using the current policy.
        This event is triggered before collecting new samples.
        """
        if self.steps_for_actor_freeze is not None:
            if (
                self.num_timesteps > self.steps_for_actor_freeze
            ) and not self.was_unfrozen:
                # unfreeze actor
                for net in self.actor_nets:
                    net.requires_grad_(True)
                    net.set_training_mode(True)
                    print(f"Unfrozen net {net.__doc__[5:40]}")
                self.was_unfrozen = True
        return True

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        return True

    def _on_training_end(self) -> None:
        return True


class VisualizationCallback(BaseCallback):
    """
    Custom callback for visualizing each episode and the optimal transport (OT) reward
    during the training.
    The Q values for some held-out demos can also be evaluated and visualized.
    """

    def __init__(
        self,
        output_dir=None,
        run_id=None,
        rl_algorithm=None,
        save_video=True,
        save_plots=True,
        eval_Q=True,
        verbose=0,
        eval_demo_path=None,
        eval_demo_number=0,
        eval_demo_indices=None,
    ):
        super().__init__(verbose)
        self.episode_no = 0
        self.save_video = save_video
        self.save_plots = save_plots
        self.eval_Q = eval_Q
        self.previous_total_steps = 0
        self.rl_algorithm = rl_algorithm
        self.eval_demo_path = eval_demo_path
        self.eval_demo_number = eval_demo_number
        self.eval_demo_indices = eval_demo_indices
        if self.eval_demo_path is not None:
            self.eval_demos = ReplayBuffer.copy_from_path(
                self.eval_demo_path, keys=["img", "state", "action"]
            )
        # Create the visuals dir.
        if output_dir:
            self.visuals_path = output_dir + f"/visuals/{run_id}"
            pathlib.Path(self.visuals_path).mkdir(parents=True, exist_ok=True)

    def _on_training_start(self):
        self.demo = self.training_env.envs[0].demo
        self.ot_config = self.training_env.envs[0].ot_config
        if self.demo is None:
            print("WARN: No demo found in the environment, not using OT rewards.")
        return True

    def _on_rollout_start(self):
        # Initialize the episode data.
        self.episode_images = [self.training_env.render()]
        self.episode_observations = [self.training_env.envs[0].residual_obs]
        self.episode_rewards = []
        self.episode_success = []
        print("Starting the rollout...")
        return True

    def _on_step(self):
        # Store the step data.
        self.episode_images.append(self.training_env.render())
        self.episode_observations.append(self.training_env.envs[0].residual_obs)
        self.episode_rewards.append(self.training_env.buf_rews[0])
        self.episode_success.append(self.training_env.buf_infos[0]["is_success"])
        return True

    def _on_rollout_end(self):
        # Drop the last image and observation since they belong to the next episode.
        self.episode_images = np.asarray(self.episode_images[:-1])
        self.episode_observations = np.asarray(self.episode_observations[:-1])
        episode_length = (
            self.training_env.envs[0].total_steps - self.previous_total_steps
        )
        self.previous_total_steps = self.training_env.envs[0].total_steps
        # Confirm the episode data matches with the episode length.
        assert len(self.episode_images) == episode_length
        assert len(self.episode_observations) == episode_length
        assert len(self.episode_rewards) == episode_length
        print(f"Episode {self.episode_no} done w/ {episode_length} steps.")
        # Compute the OT rewards.
        if self.demo is not None and self.training_env.envs[0].reward_type == "ot":
            self.episode_observations = (
                torch.tensor(self.episode_observations)
                .squeeze(1)
                .to(self.training_env.envs[0].device)
            )
            self.ot_rewards = ot_utils.compute_ot_reward_per_config(
                episode_observation=self.episode_observations,
                demo=self.training_env.envs[0].demo,
                ot_config=self.training_env.envs[0].ot_config,
                device=self.training_env.envs[0].device,
            )
            wandb.log({"train/total_reward_ot": np.sum(self.ot_rewards)})
        else:
            self.ot_rewards = np.nan * np.ones(episode_length)
        wandb.log({"train/total_reward": np.sum(self.episode_rewards)})
        # Log success.
        wandb.log({"train/success_end": 1 if self.episode_success[-1] else 0})
        wandb.log({"train/success_any": 1 if np.any(self.episode_success) else 0})
        # Save as a video.
        if self.save_video:
            video_path = self.visuals_path + f"/episode_{self.episode_no}.mp4"
            video_writer = cv2.VideoWriter(
                filename=video_path,
                fourcc=cv2.VideoWriter_fourcc(*"avc1"),
                fps=10,
                frameSize=self.episode_images.shape[1:3],
            )
            for frame in self.episode_images:
                video_writer.write(frame)
            print(f"Recording the episode to {video_path}")
        # Plot and save the OT rewards.
        fig, axs = plt.subplots(nrows=2, ncols=1)
        axs[0].plot(self.episode_rewards, "b-")
        axs[1].plot(self.ot_rewards, "r-.")
        axs[0].set_ylabel("Env Reward")
        axs[1].set_ylabel("OT Reward")
        axs[1].set_xlabel("Episode Step")
        axs[0].set_ylim([0, 1.01])
        axs[1].set_ylim([-1.0, 0.01])
        for ax in axs:
            ax.grid()
            ax.set_xlim([0, episode_length])
        fig.suptitle(f"Episode {self.episode_no}")
        if self.save_plots:
            plt.savefig(self.visuals_path + f"/rewards_episode_{self.episode_no}.png")
            print(f"Saving the plots to {self.visuals_path}")
        # Log the reward plot and the video.
        # NOTE(aykut): Not using the previously generated video because couldn't find
        # a video codec that is compatible with both cv2 and wandb/chrome.
        wandb.log(
            {
                "train/reward": plt,
                "train/video": wandb.Video(
                    np.transpose(self.episode_images, (0, 3, 1, 2)),
                    fps=10,
                    caption=f"Episode {self.episode_no}",
                ),
            }
        )
        plt.close(fig)

        # Evaluate the Q function and plot the Q values.
        if self.eval_Q:
            self._eval_Q()

        # Increase the episode counter.
        self.episode_no += 1
        return True

    def _monotonicity_index(self,variable):
        increases = np.sum(np.diff(variable) > 0)
        total_steps = len(variable) - 1
        return increases / total_steps if total_steps > 0 else 0

    def _cumulative_sum_positive_diffs(self,variable):
        positive_diffs = np.maximum(0, np.diff(variable))
        return np.sum(positive_diffs)

    def _total_variation(self,variable):
        return np.sum(np.abs(np.diff(variable)))

    def _eval_Q(self):
        """
        Evaluate the current Q function and make plot.
        """

        # Get the base policy, residual policy, and environment.
        base_policy = self.training_env.envs[0].unwrapped.env.base_policy
        residual_policy = self.model
        env = self.training_env.envs[0]

        rl_algorithm = self.rl_algorithm
        n_obs_steps = self.training_env.envs[0].n_obs_steps
        n_act_steps = self.training_env.envs[0].n_act_steps
        action_mag = self.training_env.envs[0].action_mag
        num_demos = self.eval_demos.n_episodes
        assert self.eval_demo_number <= num_demos, "Invalid eval demo number."

        for i in range(self.eval_demo_number):
            if self.eval_demo_indices is not None and len(self.eval_demo_indices) > i:
                eval_demo_index = self.eval_demo_indices[i]
            else:
                eval_demo_index = i
            # Get the images, actions, and states from the demo.
            start, stop = (
                self.eval_demos.get_episode_slice(eval_demo_index).start,
                self.eval_demos.get_episode_slice(eval_demo_index).stop,
            )
            images = self.eval_demos["img"][start:stop]
            actions = self.eval_demos["action"][start:stop]
            normalized_images = np.transpose(images / 255, (0, 3, 1, 2))
            agent_pos = self.eval_demos["state"][start:stop, :2]  # in pixels
            block_pos = self.eval_demos["state"][start:stop, 2:4]  # in pixels
            block_rot = self.eval_demos["state"][start:stop, 4]  # in radians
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

            episode_images = []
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

            obs = env.add_normalized_base_action(obs_np, base_actions)
            obs = torch.from_numpy(obs).to("cuda:0").float()
            if rl_algorithm != "dqn":
                residual_action = torch.from_numpy(norm_res_action).to("cuda:0").float()
                Q_vals = residual_policy.critic.q1_forward(obs, residual_action)
            else:
                residual_action = torch.from_numpy(discrete_actions).to("cuda:0").long()
                Q_vals_ = residual_policy.q_net(obs)  # Q values for all actions
                indices = torch.arange(Q_vals_.size(0)).unsqueeze(-1)
                # Get the indices of the Q values for the actions taken
                Q_vals = Q_vals_[indices, residual_action]

            # Plot Q values vs. time.
            Q_vals = Q_vals.detach().cpu().numpy()
            Q_vals = np.squeeze(Q_vals)
            time = np.arange(stop - start)
            correlation, p_value = spearmanr(time, Q_vals)
            kendall_tau, _ = kendalltau(time, Q_vals)
            mi = self._monotonicity_index(Q_vals)
            cumulative_sum = self._cumulative_sum_positive_diffs(Q_vals)
            tv = self._total_variation(Q_vals)
            plt.plot(time, Q_vals[:])
            plt.xlabel("Time Step")
            plt.ylabel("Q Value")

            for t_step in range(stop - start):
                time = np.arange(t_step+1)
                fig, axs = plt.subplots(2, 1)
                axs[0].cla()
                axs[1].cla()
                axs[0].imshow(images[t_step] / 255)
                axs[1].plot(time, Q_vals[:t_step+1])
                axs[1].set_xlabel("Time Step")
                axs[1].set_ylabel("Q Value")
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
            episode_images = np.stack(episode_images)

            if self.save_plots:
                plt.savefig(
                    self.visuals_path + f"/Q_vals{i}_episode_{self.episode_no}.png"
                )
                print(f"Saving Q eval plots to {self.visuals_path}")
                wandb.log(
                    {
                        f"eval/Q_monotonicity_{i}": correlation,
                        f"eval/Q_kendall_tau_{i}": kendall_tau,
                        f"eval/Q_monotonicity_index_{i}": mi,
                        f"eval/Q_cumulative_sum_{i}": cumulative_sum,
                        f"eval/Q_total_variation_{i}": tv,
                        f"eval/Q_eval_{i}": plt,
                        f"eval/Q_eval_video_{i}": wandb.Video(
                            np.transpose(episode_images, (0, 3, 1, 2)),
                            fps=10,
                        ),
                    }
                )
            plt.close()


class EvalCallback(EventCallback):
    """
    Callback for evaluating an agent.

    .. warning::

      When using multiple environments, each call to  ``env.step()``
      will effectively correspond to ``n_envs`` steps.
      To account for that, you can use ``eval_freq = max(eval_freq // n_envs, 1)``

    :param eval_env: The environment used for initialization
    :param callback_on_new_best: Callback to trigger
        when there is a new best model according to the ``mean_reward``
    :param callback_after_eval: Callback to trigger after every evaluation
    :param n_eval_episodes: The number of episodes to test the agent
    :param eval_freq: Evaluate the agent every ``eval_freq`` call of the callback.
    :param log_path: Path to a folder where the evaluations (``evaluations.npz``)
        will be saved. It will be updated at each evaluation.
    :param best_model_save_path: Path to a folder where the best model
        according to performance on the eval env will be saved.
    :param deterministic: Whether the evaluation should
        use a stochastic or deterministic actions.
    :param render: Whether to render or not the environment during evaluation
    :param verbose: Verbosity level: 0 for no output, 1 for indicating information about evaluation results
    :param warn: Passed to ``evaluate_policy`` (warns if ``eval_env`` has not been
        wrapped with a Monitor wrapper)
    """

    def __init__(
        self,
        eval_env: Union[gym.Env, VecEnv],
        callback_on_new_best: Optional[BaseCallback] = None,
        callback_after_eval: Optional[BaseCallback] = None,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
        eval_random_seed=None,
        anneal_noise=False,
        anneal_noise_factor=None,
        anneal_noise_margin=None,
    ):
        super().__init__(callback_after_eval, verbose=verbose)

        self.callback_on_new_best = callback_on_new_best
        if self.callback_on_new_best is not None:
            # Give access to the parent
            self.callback_on_new_best.parent = self

        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        self.last_mean_reward = -np.inf
        self.deterministic = deterministic
        self.render = render
        self.warn = warn
        self.eval_random_seed = eval_random_seed
        self.anneal_noise = anneal_noise
        self.anneal_noise_factor = anneal_noise_factor
        self.anneal_noise_margin = anneal_noise_margin
        # Convert to VecEnv for consistency
        if not isinstance(eval_env, VecEnv):
            # type: ignore[list-item, return-value]
            eval_env = DummyVecEnv([lambda: eval_env])

        self.eval_env = eval_env
        self.best_model_save_path = best_model_save_path
        # Logs will be written in ``evaluations.npz``
        if log_path is not None:
            log_path = os.path.join(log_path, "evaluations")
        self.log_path = log_path
        self.evaluations_results: List[List[float]] = []
        self.evaluations_timesteps: List[int] = []
        self.evaluations_length: List[List[int]] = []
        # For computing success rate
        self._is_success_buffer: List[bool] = []
        self.evaluations_successes: List[List[bool]] = []

    def _init_callback(self) -> None:
        # Does not work in some corner cases, where the wrapper is not the same
        if not isinstance(self.training_env, type(self.eval_env)):
            warnings.warn(
                "Training and eval env are not of the same type"
                f"{self.training_env} != {self.eval_env}"
            )

        # Create folders if needed
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
        if self.log_path is not None:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        # Init callback called on new best model
        if self.callback_on_new_best is not None:
            self.callback_on_new_best.init_callback(self.model)

    def _log_success_callback(
        self, locals_: Dict[str, Any], globals_: Dict[str, Any]
    ) -> None:
        """
        Callback passed to the  ``evaluate_policy`` function
        in order to log the success rate (when applicable),
        for instance when using HER.

        :param locals_:
        :param globals_:
        """
        info = locals_["info"]

        if locals_["done"]:
            maybe_is_success = info.get("is_success")
            if maybe_is_success is not None:
                self._is_success_buffer.append(maybe_is_success)

    def _on_step(self) -> bool:
        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Sync training and eval env if there is VecNormalize
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                        "and warning above."
                    ) from e

            # Reset success rate buffer
            self._is_success_buffer = []

            for env in self.eval_env.envs:
                if self.eval_random_seed is not None:
                    env.unwrapped.reset(self.eval_random_seed)
                else:
                    env.unwrapped.reset()
            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._log_success_callback,
            )

            if self.log_path is not None:
                assert isinstance(episode_rewards, list)
                assert isinstance(episode_lengths, list)
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    ep_lengths=self.evaluations_length,
                    **kwargs,
                )

            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(
                episode_lengths
            )
            self.last_mean_reward = float(mean_reward)

            if self.verbose >= 1:
                print(
                    f"Eval num_timesteps={self.num_timesteps}, "
                    f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}"
                )
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")
            # Log the mean reward and episode length across eval envs.
            wandb.log(
                {
                    "eval/mean_reward": float(mean_reward),
                    "eval/mean_ep_length": mean_ep_length,
                }
            )
            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                wandb.log({"eval/success_rate_end": float(success_rate)})

            # Dump log so the evaluation results are printed with the correct timestep
            wandb.log({"time/total_timesteps": self.num_timesteps})
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(
                        os.path.join(self.best_model_save_path, "best_model")
                    )
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()
                if (
                    self.anneal_noise
                    and (mean_reward - self.best_mean_reward) / self.best_mean_reward
                    > self.anneal_noise_margin
                ):
                    num_actions = self.training_env.action_space.shape[-1]
                    noise_magnitude = self.model.action_noise._sigma[0]
                    noise_magnitude *= self.anneal_noise_factor
                    self.model.action_noise = NormalActionNoise(
                        mean=np.zeros(num_actions),
                        sigma=noise_magnitude * np.ones(num_actions),
                    )
                    print(f"Reduced action noise to {self.model.action_noise}")
                    self.last_time_action_noise_changed = self.num_timesteps

                self.best_mean_reward = float(mean_reward)
            wandb.log({"eval/best_mean_reward": self.best_mean_reward})
            self.logger.record("eval/best_mean_reward", self.best_mean_reward)
            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training

    def update_child_locals(self, locals_: Dict[str, Any]) -> None:
        """
        Update the references to the local variables.

        :param locals_: the local variables during rollout collection
        """
        if self.callback:
            self.callback.update_locals(locals_)
