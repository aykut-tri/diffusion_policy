'''
Train an RLHF model from preferences of trajectory segment pairs.
'''
import random
from imitation.algorithms import preference_comparisons
from imitation.rewards.reward_nets import BasicRewardNet
from imitation.util.networks import RunningNorm
import click
from imitation.data.types import (
    AnyPath,
    TrajectoryPair,
    TrajectoryWithRew,
    Trajectory,
    TrajectoryWithRewPair,
    Transitions,
)
import torch
import os
import pickle
import numpy as np
from gymnasium import spaces
from rl_helpers.env_helpers import build_reward_net

def format_im(list_im):
    formated_im = []
    for im in list_im:
        im_normalized = im/255
        formated_im.append(im_normalized.astype(np.float32))
    return np.array(formated_im)


@click.command()
@click.option("-i", "--query_dir", required=True)
@click.option("-o", "--output_dir", required=True)
def main(query_dir, output_dir):

    # Explore the files in the directory.
    files = [query_dir+"/"+f for f in os.listdir(query_dir) if os.path.isfile(query_dir+"/"+f)]
    queries = []
    n_ep = 0

    for file in files:
        if ".pkl" in file:
            with open(file, 'rb') as f:
                query = pickle.load(f)
            queries.append(query)
            n_ep +=1
    print(f"Found {n_ep} queries")

    dataset = preference_comparisons.PreferenceDataset()
    rng = np.random.default_rng(12345)
    fragments = []
    preferences = []
    for query in queries:

        fragment1 = Trajectory(
                obs=format_im(query[0]["images"]),
                acts=np.array(query[0]["actions"][1:]).astype(np.float32),
                terminal=query[0]["truncated_list"][-1] or query[0]["terminated_list"][-1],
                infos=None
            )
        fragment2 = Trajectory(
                obs=format_im(query[1]["images"]),
                acts=np.array(query[1]["actions"][1:]).astype(np.float32),
                terminal=query[1]["truncated_list"][-1] or query[1]["terminated_list"][-1],
                infos=None
            )
        pair = [fragment1, fragment2]
        fragments.append(pair)

        preferences.append(query[2][0])

    preferences_ = np.array(preferences).astype(np.float32)
    dataset.push(fragments, preferences_)

    render_size = query[0]["images"][0].shape[0]
    assert query[0]["images"][0].shape[0] == query[0]["images"][0].shape[1]

    reward_net = build_reward_net(render_size)

    preference_model = preference_comparisons.PreferenceModel(reward_net)
    reward_trainer = preference_comparisons.BasicRewardTrainer(
        preference_model=preference_model,
        loss=preference_comparisons.CrossEntropyRewardLoss(),
        epochs=3,
        rng=rng,
    )
    reward_trainer.train(dataset, epoch_multiplier=1)
    model_file = output_dir + "/rlhf_reward_model.ckpt"
    torch.save(reward_net.state_dict(), model_file)
    print(f"Model saved at {model_file}")

if __name__ == "__main__":
    main()
