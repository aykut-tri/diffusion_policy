"""
This script provides methods for the training and evaluation of a
residual policy that complements a diffusion policy for the push-T task.
"""

import pathlib
import ray
from ray.tune.registry import register_env
from typing import Optional, Sequence
import click
import os
import cv2
import numpy as np
import torch
import wandb
from ray import air
from ray import tune, train
from ray.rllib.algorithms.sac import SACConfig
from diffusion_policy.env.pusht.pusht_image_residual_env import PushTImageResidualEnv

from rl_helpers.env_helpers import load_dp_policy
from multiprocessing import cpu_count
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from time import gmtime, strftime


class EnvRenderCallback(DefaultCallbacks):
    """A custom callback to render the environment.

    This can be used to create videos of the episodes for some or all EnvRunners
    and some or all env indices (in a vectorized env). These videos can then
    be sent to e.g. WandB as shown in this example script here.

    We override the `on_episode_step` method to create a single ts render image
    and temporarily store it in the Episode object.
    """

    def __init__(self, env_runner_indices: Optional[Sequence[int]] = None):
        super().__init__()

        # Only render and record on certain EnvRunner indices?
        self.env_runner_indices = env_runner_indices
        # Per sample round (on this EnvRunner), we want to only log the best- and
        # worst performing episode's videos in the custom metrics. Otherwise, too much
        # data would be sent to WandB.
        self.best_episode_and_return = (None, float("-inf"))
        self.worst_episode_and_return = (None, float("inf"))
        self.images_buffer=[]

    def on_episode_step(
        self,
        *,
        episode,
        env_runner=None,
        metrics_logger=None,
        env=None,
        worker=None,
        base_env=None,
        policies=None,
        env_index,
        rl_module=None,
        **kwargs,
    ) -> None:
        """On each env.step(), we add the render image to our Episode instance.

        Note that this would work with MultiAgentEpisodes as well.
        """

        if env is None:
            env=base_env


        image = env.vector_env.envs[0].render()

        self.images_buffer.append(image)

    def on_episode_end(
        self,
        *,
        episode,
        env_runner=None,
        metrics_logger=None,
        env=None,
        env_index,
        rl_module=None,
        worker=None,
        base_env=None,
        policies=None,
        **kwargs,
    ) -> None:
        """Computes episode's return and compiles a video, iff best/worst in this iter.

        Note that the actual logging to the EnvRunner's MetricsLogger only happens
        at the very env of sampling (when we know, which episode was the best and
        worst). See `on_sample_end` for the implemented logging logic.
        """
        # Get the episode's return.
        episode_return = episode.total_reward

        # Better than the best or worse than worst Episode thus far?
        if (
            episode_return > self.best_episode_and_return[1]
            or episode_return < self.worst_episode_and_return[1]
        ):
            # Pull all images from the temp. data of the episode.
            images = self.images_buffer


            # `video` is from the best episode in this cycle (iteration).
            if episode_return > self.best_episode_and_return[1]:
                self.best_episode_and_return = (images, episode_return)
            # `video` is worst in this cycle (iteration).
            else:
                self.worst_episode_and_return = (images, episode_return)
        self.images_buffer = []

    def on_sample_end(
        self,
        *,
        env_runner=None,
        metrics_logger=None,
        samples,
        metrics=None,
        **kwargs,
    ) -> None:
        """Logs the best and worst video to this EnvRunner's MetricsLogger."""

        # Create a video from the images by simply stacking them AND
        # adding an extra B=1 dimension. Note that Tune's WandB logger currently
        # knows how to log the different data types by the following rules:
        # array is shape=3D -> An image (c, h, w).
        # array is shape=4D -> A batch of images (B, c, h, w).
        # array is shape=5D -> A video (1, L, c, h, w), where L is the length of the
        # video.
        # -> Make our video ndarray a 5D one.
        # video = np.expand_dims(np.stack(images, axis=0), axis=0)


        if self.best_episode_and_return[0] is not None:

            images_list = self.best_episode_and_return[0]
            width= images_list[0].shape[0]
            height= images_list[0].shape[1]
            preffix = strftime("%H_%M_%S", gmtime())

            mfile = f"~/ray_results/best_{preffix}.avi"
            fps = 10
            video = cv2.VideoWriter(mfile, 0, fps, (width,height))
            for image in images_list:
                video.write(image)
            video.release()
            print(f"best video saved in {mfile}, frames={len(images_list)}")

            self.best_episode_and_return = (None, float("-inf"))
        # Worst video.
        if self.worst_episode_and_return[0] is not None:
            images_list = self.worst_episode_and_return[0]
            width= images_list[0].shape[0]
            height= images_list[0].shape[1]
            preffix = strftime("%H_%M_%S", gmtime())
            mfile = f"~/ray_results/worst_{preffix}.avi"
            video = cv2.VideoWriter(mfile, 0, 10, (width,height))
            for image in images_list:
                video.write(image)
            video.release()
            print(f"worst video saved in {mfile}, frames={len(images_list)}")

            self.worst_episode_and_return = (None, float("inf"))


def train_residual_policy(
    checkpoint,
    demo_path,
    output_dir,
    test,
    device,
):

    # Set up the output directory.
    if output_dir:
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load the checkpoint.
    print("Loading the base policy...")
    policy, cfg = load_dp_policy(checkpoint, device)
    seed = 0

    def env_creator():
        from diffusion_policy.env.pusht.pusht_image_residual_env import PushTImageResidualEnv
        print("CUDA_VISIBLE_DEVICES",os.getenv("CUDA_VISIBLE_DEVICES"))

        if torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"
        policy, cfg = load_dp_policy(checkpoint, device)

        env = PushTImageResidualEnv(
                config=cfg,
                base_policy=policy,
                demo_path=None,
                num_demos=10,
                reward_type="keypoints",
                episode_length=200,
                residual_action_mag=15,
                success_bonus=100,
            )

        env.robot_init_x_range = [399, 400]
        env.robot_init_y_range = [199, 200]
        env.object_init_x_range = [349, 350]
        env.object_init_y_range = [349, 350]
        env.object_init_angle_default = np.pi/2
        env.object_init_angle_range = 1e-3
        env._goal_pose = np.array([256, 256, np.pi/4])
        env.reset(seed=seed)
        return env

    localGpu_num = torch.cuda.device_count()
    localGpu_str = str(list(range(localGpu_num))).strip('[]')
    os.environ['CUDA_VISIBLE_DEVICES']=localGpu_str
    print("CUDA_VISIBLE_DEVICES",os.getenv("CUDA_VISIBLE_DEVICES"))

    ray.init(num_cpus=cpu_count(), local_mode=False)

    register_env("PushTImageResidual", lambda config: env_creator())

    assert torch.cuda.is_available(), "no torch main"

    config = (
        SACConfig()
        .training(
            gamma=0.99, lr=0.00001,
            train_batch_size=256,
            tau=0.005,
            num_steps_sampled_before_learning_starts=1000,
            q_model_config={
                "fcnet_hiddens": [400, 300],
                "fcnet_activation": "relu",
            },
            policy_model_config={
                "fcnet_hiddens": [400, 300],
                "fcnet_activation": "relu",
            },
            )
        .evaluation(
            evaluation_num_env_runners=1,
            evaluation_interval=1,
            evaluation_duration=3,
            evaluation_duration_unit="episodes",
            evaluation_parallel_to_training=True,
            )
        .callbacks(EnvRenderCallback)
        .resources(
            num_gpus_per_worker=0.5,
            )
        .learners(
            num_learners=1,
            num_gpus_per_learner=1
            )

        .environment(
            "PushTImageResidual",
            )
        .env_runners(num_env_runners=1)
    )
    config.seed = seed

    results = tune.Tuner(
        "SAC",
        run_config=air.RunConfig(
            stop={
                "training_iteration":50,
                },
            callbacks=[WandbLoggerCallback(
                project="ray-fish",
                upload_checkpoints=True,
                )],
            checkpoint_config=air.CheckpointConfig(
                checkpoint_frequency=10,
                checkpoint_at_end=True,
                ),
            ),
        param_space=config.to_dict(),
    ).fit()


checkpoint = "data/weak_policy/pusht_image_downsampled_25_latest.ckpt"
output_dir = "data/temp"
target_demo_path = "data/condition_A/data.zarr"

@click.command()
@click.option("-c", "--checkpoint", default=checkpoint, required=False)
@click.option("-p", "--demo_path", default=target_demo_path, required=False)
@click.option("-o", "--output_dir", default=output_dir, required=False)
@click.option("-t", "--test", is_flag=True, default=False)
@click.option("-d", "--device", default="cuda:0")
def main(
    checkpoint,
    demo_path,
    output_dir,
    test,
    device,
):
    train_residual_policy(
        checkpoint,
        demo_path,
        output_dir,
        test,
        device,
    )


if __name__ == "__main__":
    main()
