"""
RoboTwin HDF5 Dataset adapter for VITA.

Expected batch format:
    batch['observation.cam_high']:       (B, obs_horizon, C, H, W) float [0,1]
    batch['observation.cam_left_wrist']: (B, obs_horizon, C, H, W) float [0,1]
    batch['observation.cam_right_wrist']:(B, obs_horizon, C, H, W) float [0,1]
    batch['observation.state']:          (B, obs_horizon, state_dim)
    batch['action']:                     (B, pred_horizon, action_dim)
"""

import os
import json
import h5py
import torch
import numpy as np
from torch.utils.data import Dataset


class RoboTwinDataset(Dataset):

    IMAGE_KEYS = [
        'observation.cam_high',
        'observation.cam_left_wrist',
        'observation.cam_right_wrist',
    ]
    CAM_NAMES = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
    STATE_KEY = 'observation.state'
    ACTION_KEY = 'action'

    def __init__(self, dataset_path, pred_horizon=16, obs_horizon=1):
        super().__init__()
        self.dataset_path = dataset_path
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon

        # Load stats
        stats_path = os.path.join(os.path.dirname(dataset_path), "stats.json")
        with open(stats_path, "r") as f:
            raw_stats = json.load(f)

        self.stats = {
            self.STATE_KEY: {
                "mean": torch.tensor(raw_stats['state_mean'], dtype=torch.float32),
                "std": torch.tensor(raw_stats['state_std'], dtype=torch.float32),
            },
            self.ACTION_KEY: {
                "mean": torch.tensor(raw_stats['action_mean'], dtype=torch.float32),
                "std": torch.tensor(raw_stats['action_std'], dtype=torch.float32),
            },
        }
        for img_key in self.IMAGE_KEYS:
            self.stats[img_key] = {
                "mean": torch.tensor([[[0.485]], [[0.456]], [[0.406]]], dtype=torch.float32),
                "std": torch.tensor([[[0.229]], [[0.224]], [[0.225]]], dtype=torch.float32),
            }

        # Index valid windows
        self.windows = []
        window_len = obs_horizon + pred_horizon - 1

        with h5py.File(dataset_path, "r") as f:
            self.num_episodes = f["meta"].attrs["num_episodes"]
            for i in range(self.num_episodes):
                ep_key = f"episode_{i}"
                if ep_key not in f:
                    continue
                ep_len = f[ep_key]["action"].shape[0]
                for start in range(max(ep_len - window_len + 1, 1)):
                    end = min(start + window_len, ep_len)
                    self.windows.append((ep_key, start, end))

        self.num_frames = len(self.windows)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        ep_key, start, end = self.windows[idx]
        actual_len = end - start
        total_len = self.obs_horizon + self.pred_horizon - 1

        with h5py.File(self.dataset_path, "r") as f:
            ep = f[ep_key]
            qpos = ep["observations/qpos"][start:end].astype(np.float32)
            action = ep["action"][start:end].astype(np.float32)

        # Pad if needed
        pad_len = total_len - actual_len
        if pad_len > 0:
            qpos = np.pad(qpos, ((0, pad_len), (0, 0)), mode='edge')
            action = np.pad(action, ((0, pad_len), (0, 0)), mode='edge')

        obs_slice = slice(0, self.obs_horizon)
        act_start = self.obs_horizon - 1
        act_slice = slice(act_start, act_start + self.pred_horizon)

        sample = {
            self.STATE_KEY: torch.from_numpy(qpos[obs_slice]),     # (S, 14)
            self.ACTION_KEY: torch.from_numpy(action[act_slice]),  # (pred_horizon, 14)
        }

        # Load raw images
        with h5py.File(self.dataset_path, "r") as f:
            ep = f[ep_key]
            for cam, img_key in zip(self.CAM_NAMES, self.IMAGE_KEYS):
                imgs = ep[f"observations/{cam}"][start:end]
                if pad_len > 0:
                    imgs = np.pad(imgs, ((0, pad_len), (0, 0), (0, 0), (0, 0)), mode='edge')
                sample[img_key] = torch.from_numpy(
                    imgs[obs_slice]
                ).permute(0, 3, 1, 2).float() / 255.0  # (S, 3, H, W)

        return sample
