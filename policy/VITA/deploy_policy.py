"""
RoboTwin deployment interface for VITA / VITA-LeWM policy.

Implements RoboTwin's standard policy interface:
    encode_obs, get_model, eval, reset_model
"""

import sys
import os
import numpy as np
import torch
import cv2

POLICY_DIR = os.path.dirname(os.path.abspath(__file__))
if POLICY_DIR not in sys.path:
    sys.path.insert(0, POLICY_DIR)

from omegaconf import OmegaConf
# Trigger policy registration
import vita_lewm_policy  # noqa: F401
from flare.factory import get_policy_class


def encode_obs(observation):
    """Convert RoboTwin observation to model-ready format."""
    IMG_SIZE = 224

    def process_cam(rgb_bgr):
        img = cv2.resize(rgb_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0  # (3, H, W)

    cam_high = process_cam(observation["observation"]["head_camera"]["rgb"])
    cam_left = process_cam(observation["observation"]["left_camera"]["rgb"])
    cam_right = process_cam(observation["observation"]["right_camera"]["rgb"])

    qpos = (
        observation["joint_action"]["left_arm"]
        + [observation["joint_action"]["left_gripper"]]
        + observation["joint_action"]["right_arm"]
        + [observation["joint_action"]["right_gripper"]]
    )
    qpos = torch.tensor(qpos, dtype=torch.float32)

    return {
        "cam_high": cam_high,
        "cam_left": cam_left,
        "cam_right": cam_right,
        "qpos": qpos,
    }


def get_model(usr_args):
    """Build and load VITA/VITA-LeWM model."""
    # Load config
    config_path = os.path.join(POLICY_DIR, "config.yaml")
    cfg = OmegaConf.load(config_path)

    device = torch.device(usr_args.get('device', 'cuda:0'))

    # Load stats from processed data
    import json
    stats_path = os.path.join(
        POLICY_DIR,
        cfg.data.get('processed_root', 'processed_data'),
        f"sim-{usr_args.get('task_name', cfg.task.name)}",
        f"{usr_args.get('task_config', cfg.task_config)}-{cfg.data.expert_data_num}",
        "stats.json",
    )
    with open(stats_path) as f:
        raw_stats = json.load(f)

    from robotwin_dataset import RoboTwinDataset
    stats = {
        RoboTwinDataset.STATE_KEY: {
            "mean": torch.tensor(raw_stats['state_mean']),
            "std": torch.tensor(raw_stats['state_std']),
        },
        RoboTwinDataset.ACTION_KEY: {
            "mean": torch.tensor(raw_stats['action_mean']),
            "std": torch.tensor(raw_stats['action_std']),
        },
    }
    for img_key in RoboTwinDataset.IMAGE_KEYS:
        stats[img_key] = {
            "mean": torch.tensor([[[0.485]], [[0.456]], [[0.406]]]),
            "std": torch.tensor([[[0.229]], [[0.224]], [[0.225]]]),
        }

    # Build model
    policy_cls = get_policy_class(cfg.policy.name)
    model = policy_cls(cfg, stats)

    # Load checkpoint
    ckpt_path = usr_args.get('checkpoint_path', None)
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if 'model' in ckpt:
            model.load_state_dict(ckpt['model'], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
        print(f"[VITA-LeWM] Loaded checkpoint: {ckpt_path} (step {ckpt.get('step', '?')})")

        # Apply EMA if available
        if 'ema' in ckpt and ckpt['ema'] is not None:
            try:
                from diffusers.training_utils import EMAModel
                ema = EMAModel(parameters=model.parameters(), power=0.75)
                ema.load_state_dict(ckpt['ema'])
                ema.copy_to(model.parameters())
                print("[VITA-LeWM] Applied EMA weights")
            except Exception as e:
                print(f"[VITA-LeWM] EMA load skipped: {e}")
    else:
        print(f"[VITA-LeWM] Warning: no checkpoint loaded (path={ckpt_path})")

    model = model.to(device)
    model.eval()
    model.device = device
    model.obs_cache = []

    return model


def eval(TASK_ENV, model, observation):
    """Generate action chunk and execute action_horizon steps."""
    device = model.device
    obs = encode_obs(observation)

    # Build batch dict in VITA format: (B=1, S=obs_horizon, ...)
    batch = {
        'observation.cam_high': obs['cam_high'].unsqueeze(0).unsqueeze(0).to(device),
        'observation.cam_left_wrist': obs['cam_left'].unsqueeze(0).unsqueeze(0).to(device),
        'observation.cam_right_wrist': obs['cam_right'].unsqueeze(0).unsqueeze(0).to(device),
        'observation.state': obs['qpos'].unsqueeze(0).unsqueeze(0).to(device),
    }

    # Use VITA's native select_action
    with torch.no_grad():
        action = model.select_action(batch)  # (1, action_dim)

    action = action.squeeze(0).cpu().numpy()
    TASK_ENV.take_action(action)
    observation = TASK_ENV.get_obs()

    return observation


def reset_model(model):
    """Reset model state at start of each episode."""
    model.reset()
    model.obs_cache = []
