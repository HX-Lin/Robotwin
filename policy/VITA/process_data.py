"""
Data processing script for VITA-LeWM on RoboTwin.

Reads RoboTwin raw HDF5 episodes and converts them into a consolidated
HDF5 dataset suitable for VITA-LeWM training.

RoboTwin raw format (per episode*.hdf5):
    /joint_action/left_arm      (T, 7)
    /joint_action/left_gripper  (T,)
    /joint_action/right_arm     (T, 7)
    /joint_action/right_gripper (T,)
    /observation/head_camera/rgb   (T, jpeg_bytes)
    /observation/left_camera/rgb   (T, jpeg_bytes)
    /observation/right_camera/rgb  (T, jpeg_bytes)

Output format (single processed HDF5):
    /episode_{i}/observations/qpos      (T-1, 14)   float32
    /episode_{i}/observations/cam_high  (T-1, H, W, 3)  uint8
    /episode_{i}/observations/cam_left_wrist  (T-1, H, W, 3)  uint8
    /episode_{i}/observations/cam_right_wrist (T-1, H, W, 3)  uint8
    /episode_{i}/action                 (T-1, 14)   float32
    /meta/num_episodes                  scalar
    /meta/img_height, /meta/img_width   scalars

Usage:
    python process_data.py <task_name> <task_config> <expert_data_num> [--img_size 224]
"""

import os
import sys
import argparse
import json
import numpy as np
import cv2
import h5py


def decode_image(jpeg_bytes, target_size=(224, 224)):
    """Decode JPEG bytes to RGB numpy array and resize."""
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if target_size is not None:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
    return img


def load_episode(episode_path, img_size=(224, 224)):
    """Load a single RoboTwin HDF5 episode and return arrays."""
    with h5py.File(episode_path, "r") as f:
        left_arm = f["/joint_action/left_arm"][()]
        left_gripper = f["/joint_action/left_gripper"][()]
        right_arm = f["/joint_action/right_arm"][()]
        right_gripper = f["/joint_action/right_gripper"][()]

        T = left_arm.shape[0]

        # Build qpos: [left_arm(7), left_gripper(1), right_arm(7), right_gripper(1)] = 14
        qpos_all = np.concatenate([
            left_arm,
            left_gripper.reshape(-1, 1),
            right_arm,
            right_gripper.reshape(-1, 1),
        ], axis=1).astype(np.float32)

        # Decode images
        cam_names = {
            'cam_high': 'head_camera',
            'cam_left_wrist': 'left_camera',
            'cam_right_wrist': 'right_camera',
        }
        images = {}
        for out_name, raw_name in cam_names.items():
            raw_data = f[f"/observation/{raw_name}/rgb"][()]
            decoded = []
            for t in range(T):
                img = decode_image(raw_data[t], target_size=img_size)
                decoded.append(img)
            images[out_name] = np.stack(decoded, axis=0)  # (T, H, W, 3)

    # qpos[t] is observation, action[t] = qpos[t+1] (next state as action target)
    qpos = qpos_all[:-1]   # (T-1, 14)
    action = qpos_all[1:]  # (T-1, 14)

    cam_high = images['cam_high'][:-1]
    cam_left = images['cam_left_wrist'][:-1]
    cam_right = images['cam_right_wrist'][:-1]

    return qpos, action, cam_high, cam_left, cam_right


def compute_stats(all_qpos, all_actions):
    """Compute mean/std for normalization."""
    qpos_cat = np.concatenate(all_qpos, axis=0)
    action_cat = np.concatenate(all_actions, axis=0)
    stats = {
        'state_mean': qpos_cat.mean(axis=0).astype(np.float32),
        'state_std': qpos_cat.std(axis=0).astype(np.float32),
        'action_mean': action_cat.mean(axis=0).astype(np.float32),
        'action_std': action_cat.std(axis=0).astype(np.float32),
    }
    # Prevent division by zero
    for k in stats:
        if 'std' in k:
            stats[k] = np.maximum(stats[k], 1e-6)
    return stats


def process(task_name, task_config, expert_data_num, img_size=224, data_root="../../data", save_root="./processed_data"):
    raw_dir = os.path.join(data_root, task_name, task_config, "data")
    save_dir = os.path.join(save_root, f"sim-{task_name}", f"{task_config}-{expert_data_num}")
    os.makedirs(save_dir, exist_ok=True)

    out_path = os.path.join(save_dir, "dataset.hdf5")
    target_size = (img_size, img_size)

    all_qpos = []
    all_actions = []
    episode_lengths = []

    print(f"Processing {expert_data_num} episodes from {raw_dir}")

    with h5py.File(out_path, "w") as out_f:
        for i in range(expert_data_num):
            ep_path = os.path.join(raw_dir, f"episode{i}.hdf5")
            if not os.path.exists(ep_path):
                print(f"Warning: {ep_path} not found, skipping")
                continue

            qpos, action, cam_high, cam_left, cam_right = load_episode(ep_path, target_size)

            grp = out_f.create_group(f"episode_{i}")
            obs_grp = grp.create_group("observations")
            obs_grp.create_dataset("qpos", data=qpos, dtype=np.float32)
            obs_grp.create_dataset("cam_high", data=cam_high, dtype=np.uint8)
            obs_grp.create_dataset("cam_left_wrist", data=cam_left, dtype=np.uint8)
            obs_grp.create_dataset("cam_right_wrist", data=cam_right, dtype=np.uint8)
            grp.create_dataset("action", data=action, dtype=np.float32)
            all_qpos.append(qpos)
            all_actions.append(action)
            episode_lengths.append(len(qpos))

            print(f"  Episode {i}: {len(qpos)} steps")

        # Meta info
        meta = out_f.create_group("meta")
        meta.attrs["num_episodes"] = len(episode_lengths)
        meta.attrs["img_height"] = img_size
        meta.attrs["img_width"] = img_size
        meta.attrs["action_dim"] = 14
        meta.attrs["state_dim"] = 14

        # Stats for normalization
        stats = compute_stats(all_qpos, all_actions)
        stats_grp = out_f.create_group("stats")
        for k, v in stats.items():
            stats_grp.create_dataset(k, data=v)

    # Also save stats as JSON for convenience
    stats_json = {k: v.tolist() for k, v in stats.items()}
    stats_json['num_episodes'] = len(episode_lengths)
    stats_json['episode_lengths'] = episode_lengths
    with open(os.path.join(save_dir, "stats.json"), "w") as f:
        json.dump(stats_json, f, indent=2)

    print(f"\nDone! Saved {len(episode_lengths)} episodes to {out_path}")
    print(f"Stats saved to {os.path.join(save_dir, 'stats.json')}")
    return save_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process RoboTwin data for VITA-LeWM")
    parser.add_argument("task_name", type=str, help="Task name (e.g. place_bread_basket)")
    parser.add_argument("task_config", type=str, help="Task config (e.g. demo_clean)")
    parser.add_argument("expert_data_num", type=int, help="Number of expert episodes")
    parser.add_argument("--img_size", type=int, default=224, help="Image resize dimension")
    parser.add_argument("--data_root", type=str, default="../../data", help="RoboTwin data root")
    parser.add_argument("--save_root", type=str, default="./processed_data", help="Output root")
    args = parser.parse_args()

    process(
        args.task_name, args.task_config, args.expert_data_num,
        img_size=args.img_size, data_root=args.data_root, save_root=args.save_root,
    )
