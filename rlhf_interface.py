from rl_helpers.env_helpers import visualize
import pickle
import pygame
import random
import click
import os
import numpy as np
import pathlib


def sample_seg(episodes):
    max_segment_length = 80
    ep1 = random.choice(episodes)
    ep2 = random.choice(episodes)

    l_ep1 = len(ep1["images"])
    l_ep2 = len(ep2["images"])
    lenghts =[l_ep1, l_ep2, max_segment_length]
    l_idx = np.argmin(lenghts)
    l_min = min(lenghts)

    ep1_indices = list(range(l_ep1-l_min+1))
    ep2_indices = list(range(l_ep2-l_min+1))
    start_idx_seg1 = random.choice(ep1_indices)
    start_idx_seg2 = random.choice(ep2_indices)

    seg1 = {
        "images": ep1["images"][start_idx_seg1:start_idx_seg1+l_min],
        "terminated_list": ep1["terminated_list"][start_idx_seg1:start_idx_seg1+l_min],
        "truncated_list": ep1["truncated_list"][start_idx_seg1:start_idx_seg1+l_min],
        "actions": ep1["actions"][start_idx_seg1:start_idx_seg1+l_min],
        "info": ep1["info"][start_idx_seg1:start_idx_seg1+l_min],
    }
    seg2 = {
        "images": ep2["images"][start_idx_seg2:start_idx_seg2+l_min],
        "terminated_list": ep2["terminated_list"][start_idx_seg2:start_idx_seg2+l_min],
        "truncated_list": ep2["truncated_list"][start_idx_seg2:start_idx_seg2+l_min],
        "actions": ep2["actions"][start_idx_seg2:start_idx_seg2+l_min],
        "info": ep2["info"][start_idx_seg2:start_idx_seg2+l_min],
    }

    return seg1, seg2

def visualize_segments(seg1, seg2, dt_ms=30):

    black = np.ones(seg1[0].shape) * 255
    preffix = "seg1/seg2"
    for im in seg1:
        im_vis = np.hstack((im, black.astype(np.uint8)))
        visualize(im_vis, title=preffix, dt_ms=dt_ms)
    for im2 in seg2:
        im_vis = np.hstack((im, im2))
        visualize(im_vis, title=preffix, dt_ms=dt_ms)

def prompt_user():
    print("Enter preference  1, 2 to choose the segment preference. 0: no preference")

    key = None
    while key not in ["1", "2", "0"]:
        key = input("Preference: ")

        if key == "0":
            preference = (0.5,0.5)
        elif key == "1":
            preference = (1,0)
        elif key == "2":
            preference = (0,1)

    return preference


@click.command()
@click.option('-i', '--data_dir', required=True)
@click.option('-nq', '--num_user_queries', default=3, type=int)
@click.option('-si', '--use_synthetic_reward', default=3, type=int)

def main(data_dir, num_user_queries, use_synthetic_reward):
    clock = pygame.time.Clock()

    # Explore files in the directory
    files = [data_dir+"/"+f for f in os.listdir(data_dir) if os.path.isfile(data_dir+"/"+f)]
    episodes = []
    n_ep = 0

    for file in files:
        if ".pkl" in file:
            with open(file, 'rb') as f:
                episode = pickle.load(f)
            episodes.append(episode)
            n_ep +=1
    print(f"Found {n_ep} episodes")

    output_dir = data_dir + "/queries"
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    for i in range(num_user_queries):
        print(f"query: {i}/{num_user_queries}")
        seg1, seg2 = sample_seg(episodes)
        visualize_segments(seg1["images"], seg2["images"])
        if use_synthetic_reward:
            preference = calc_preference_from_reward(seg1, seg2, reward_type="keypoint")
        else:
            preference = prompt_user()
        triplet = (seg1, seg2, preference)

        file = os.path.join(output_dir, f"query_{i}.pkl")
        with open(file,'wb') as f:
            pickle.dump(triplet, f)

def calc_preference_from_reward(seg1, seg2, reward_type="keypoint"):
    def calculate_seg_reward(seg):
        # Cumulative reward over the segment.
        reward = 0
        for info in seg["info"]:
            reward+= info[reward_type+"_reward"]
        return reward

    diff = calculate_seg_reward(seg1) + calculate_seg_reward(seg2)
    NO_PREFERENCE_TOLERANCE = 1
    if abs(diff) < NO_PREFERENCE_TOLERANCE:
        preference = (0.5, 0.5)
    elif diff > 0:
        preference = (1, 0)
    elif diff < 0:
        preference = (0, 1)
    print(preference, "rew_dif:", diff)
    return preference

if __name__ == "__main__":
    main()

