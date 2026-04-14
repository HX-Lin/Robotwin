"""
Training script for VITA-LeWM on RoboTwin.

Uses VITA's original training infrastructure (EMA, scheduler, etc.)
with RoboTwin HDF5 data via robotwin_dataset.py.

Usage:
    python train.py --task_name place_bread_basket --task_config demo_clean --expert_data_num 50
    python train.py --task_name place_bread_basket --task_config demo_clean --expert_data_num 50 --use_sigreg
"""

import os
import sys
import time
import yaml
import logging
import argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from omegaconf import OmegaConf, DictConfig

# Ensure local modules are importable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from robotwin_dataset import RoboTwinDataset
# Import triggers policy registration via @registry.register_policy
import vita_lewm_policy  # noqa: F401
from flare.factory import get_policy_class

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def build_config(args):
    """Build OmegaConf config from YAML + CLI overrides."""
    config_path = os.path.join(SCRIPT_DIR, args.config)
    cfg = OmegaConf.load(config_path)

    # CLI overrides
    if args.task_name:
        cfg.task.name = args.task_name
    if args.task_config:
        cfg.task_config = args.task_config
    if args.expert_data_num:
        cfg.data.expert_data_num = args.expert_data_num
    if args.device:
        cfg.device = args.device
    if args.steps:
        cfg.train.steps = args.steps
    if args.batch_size:
        cfg.train.batch_size = args.batch_size
    if args.resume_checkpoint:
        cfg.resume_checkpoint = args.resume_checkpoint
    if args.use_sigreg:
        cfg.policy.lewm.use_sigreg = True
    if args.use_lewm_vit:
        cfg.policy.lewm.use_lewm_vit = True
    if args.use_ar_predictor:
        cfg.policy.lewm.use_ar_predictor = True
        if cfg.policy.obs_horizon < 2:
            cfg.policy.obs_horizon = 3  # ARPredictor needs multi-frame
            logger.info("[LeWM] obs_horizon auto-set to 3 for ARPredictor")
    if args.lewm_checkpoint:
        cfg.policy.lewm.lewm_checkpoint = args.lewm_checkpoint
    if args.frozen_blocks is not None:
        cfg.policy.lewm.frozen_blocks = args.frozen_blocks

    return cfg


def train(cfg):
    device = torch.device(cfg.device)

    # === Data ===
    data_dir = os.path.join(
        SCRIPT_DIR,
        cfg.data.get('processed_root', 'processed_data'),
        f"sim-{cfg.task.name}",
        f"{cfg.task_config}-{cfg.data.expert_data_num}",
    )
    dataset_path = os.path.join(data_dir, "dataset.hdf5")

    if not os.path.exists(dataset_path):
        logger.error(f"Dataset not found: {dataset_path}")
        logger.error("Run process_data.py first")
        sys.exit(1)

    dataset = RoboTwinDataset(
        dataset_path,
        pred_horizon=cfg.policy.pred_horizon,
        obs_horizon=cfg.policy.obs_horizon,
    )

    # Train/val split
    n_val = max(int(len(dataset) * 0.05), 1)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    train_loader = DataLoader(
        train_set, batch_size=cfg.train.batch_size,
        shuffle=True, num_workers=cfg.train.num_workers,
        drop_last=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.train.batch_size,
        shuffle=False, num_workers=cfg.train.num_workers,
        drop_last=False, pin_memory=True,
    )

    # === Model ===
    policy_name = cfg.policy.name  # "vita" or "vita_lewm"
    policy_cls = get_policy_class(policy_name)
    model = policy_cls(cfg, dataset.stats).to(device)

    # Resume from checkpoint
    start_step = 0
    resume_path = cfg.get('resume_checkpoint', None)
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if 'model' in ckpt:
            model.load_state_dict(ckpt['model'], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
        start_step = ckpt.get('step', 0)
        logger.info(f"Loaded checkpoint from {resume_path} (step {start_step})")

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Policy: {policy_name} | {n_params/1e6:.1f}M params, {n_trainable/1e6:.1f}M trainable")

    # === Optimizer / Scheduler / EMA ===
    optimizer = model.get_optimizer()
    total_steps = cfg.train.steps
    scheduler = model.get_scheduler(optimizer, total_steps)
    ema = model.get_ema()

    # === Output ===
    output_dir = Path(SCRIPT_DIR) / "outputs" / cfg.task.name / cfg.task_config
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml")

    # === AMP ===
    use_amp = 'cuda' in str(device)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # === Training loop ===
    train_iter = iter(train_loader)
    best_val_loss = float('inf')

    logger.info(f"Starting training: step {start_step+1} -> {total_steps}, AMP={use_amp}")

    for step in range(start_step + 1, total_steps + 1):
        model.train()
        t0 = time.perf_counter()

        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        # Move to device
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        # Forward + backward
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=use_amp):
            loss, metrics = model.forward(batch)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(), float(cfg.train.grad_clip_norm), error_if_nonfinite=False,
        )
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.step(model.parameters())

        elapsed = time.perf_counter() - t0

        # Logging
        if step % cfg.train.log_freq == 0:
            lr = optimizer.param_groups[0]['lr']
            msg = f"step {step}/{total_steps}"
            for k, v in metrics.items():
                msg += f" | {k} {v:.4f}"
            msg += f" | grad {grad_norm:.2f} | lr {lr:.1e} | {elapsed:.2f}s"
            logger.info(msg)

        # Save + validate
        if step % cfg.train.save_freq == 0:
            # Validate
            model.eval()
            val_metrics = defaultdict(float)
            n_val_samples = 0
            with torch.no_grad():
                for vb in val_loader:
                    vb = {k: v.to(device, non_blocking=True) for k, v in vb.items()}
                    _, vm = model.forward(vb)
                    bs = vb[dataset.ACTION_KEY].shape[0]
                    for k, v in vm.items():
                        val_metrics[k] += v * bs
                    n_val_samples += bs
            val_metrics = {k: v / n_val_samples for k, v in val_metrics.items()}
            logger.info(f"  [val] step {step} | " + " | ".join(f"{k} {v:.4f}" for k, v in val_metrics.items()))

            # Save checkpoint
            save_dict = {
                'step': step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'config': OmegaConf.to_container(cfg),
            }
            if ema is not None:
                save_dict['ema'] = ema.state_dict()
            torch.save(save_dict, ckpt_dir / f"step_{step:07d}.pt")

            # Best model
            val_loss = val_metrics.get('loss', float('inf'))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(save_dict, ckpt_dir / "best.pt")
                logger.info(f"  New best (loss={best_val_loss:.4f})")

    # Final save
    torch.save({
        'step': total_steps,
        'model': model.state_dict(),
        'config': OmegaConf.to_container(cfg),
    }, ckpt_dir / "final.pt")
    logger.info(f"Training complete. Checkpoints in {ckpt_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VITA-LeWM on RoboTwin")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--task_name", type=str, default=None)
    parser.add_argument("--task_config", type=str, default=None)
    parser.add_argument("--expert_data_num", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--resume_checkpoint", type=str, default=None)
    parser.add_argument("--use_sigreg", action="store_true", help="Enable SIGReg regularization")
    parser.add_argument("--use_lewm_vit", action="store_true", help="Replace ResNet18 with ViT")
    parser.add_argument("--use_ar_predictor", action="store_true", help="Enable ARPredictor temporal modeling")
    parser.add_argument("--lewm_checkpoint", type=str, default=None, help="Path to LeWM ViT checkpoint")
    parser.add_argument("--frozen_blocks", type=int, default=None, help="ViT frozen blocks (-1=all, 0=none, N=first N)")
    args = parser.parse_args()

    cfg = build_config(args)
    train(cfg)
