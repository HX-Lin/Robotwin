"""
VITA-LeWM Policy: Incremental enhancement over VITA baseline.

Inherits from VITA's VitaPolicy and adds LeWM components via config switches:
  - use_sigreg: SIGReg regularization on obs_latents and action_latents
  - use_lewm_vit: Replace ResNet18 with ViT encoder (optionally LeWM pretrained)
  - use_ar_predictor: ARPredictor temporal modeling (requires obs_horizon > 1)

When all LeWM switches are off, this is identical to VITA baseline.
"""

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

from transformers import ViTModel

from flare.policies.vita.vita_policy import VitaPolicy
from flare.policies.observers.base_observer import BaseObserver
from flare.factory import registry

from lewm_modules import SIGReg, ARPredictor, ActionEmbedder

logger = logging.getLogger(__name__)


class ViTObserver(BaseObserver):
    """
    ViT-based observer that replaces ResNet18.
    Uses CLS token per camera, concatenated with state.
    Output format matches ResNetObserver: (B, n_cams * proj_dim + state_dim) when tokenize=False.
    """

    def __init__(
        self,
        state_key='observation.state',
        image_keys=['observation.image'],
        resize_shape=(224, 224),
        crop_shape=(224, 224),
        state_dim=14,
        tokenize=False,
        vit_model_name='WinKawaks/vit-small-patch16-224',
        lewm_checkpoint=None,
        frozen_blocks=-1,
        proj_dim=512,
    ):
        super().__init__(
            state_key=state_key,
            image_keys=image_keys,
            resize_shape=resize_shape,
            crop_shape=crop_shape,
        )
        self.tokenize = tokenize
        self.state_dim = state_dim
        self.proj_dim = proj_dim

        if lewm_checkpoint is not None:
            self.vit = self._load_lewm_vit(vit_model_name, lewm_checkpoint)
        else:
            self.vit = ViTModel.from_pretrained(vit_model_name)

        vit_hidden = self.vit.config.hidden_size
        self._apply_freeze(frozen_blocks)
        self.cls_proj = nn.Linear(vit_hidden, proj_dim)
        self.pool = nn.Identity()

        self.register_buffer('pixel_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('pixel_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _load_lewm_vit(self, model_name, checkpoint_path):
        vit = ViTModel.from_pretrained(model_name)
        state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        prefix = 'model.encoder.'
        vit_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if vit_dict:
            vit.load_state_dict(vit_dict, strict=False)
            logger.info(f"[ViTObserver] Loaded LeWM weights from {checkpoint_path}")
        return vit

    def _apply_freeze(self, frozen_blocks):
        if frozen_blocks == 0:
            return
        if frozen_blocks == -1:
            for p in self.vit.parameters():
                p.requires_grad = False
            return
        for p in self.vit.embeddings.parameters():
            p.requires_grad = False
        for i, block in enumerate(self.vit.encoder.layer):
            if i < frozen_blocks:
                for p in block.parameters():
                    p.requires_grad = False

    def observe(self, batch):
        b = batch[self.state_key].shape[0]
        s = batch[self.image_keys[0]].shape[1]
        n = len(self.image_keys)

        images = self.get_images(batch)
        images = (images - self.pixel_mean) / self.pixel_std

        out = self.vit(pixel_values=images, interpolate_pos_encoding=True)
        cls_tokens = out.last_hidden_state[:, 0]
        cls_proj = self.cls_proj(cls_tokens)

        features = [batch[self.state_key].flatten(start_dim=1)]
        features.append(
            einops.rearrange(cls_proj, '(b s n) d -> b (s n d)', b=b, s=s, n=n)
        )
        return torch.cat(features, dim=1)


@registry.register_policy("vita_lewm")
class VitaLeWMPolicy(VitaPolicy):
    """VITA policy with optional LeWM enhancements."""

    def __init__(self, config, stats):
        super().__init__(config, stats)

        lewm_cfg = config.policy.get('lewm', {})

        # --- ViT Observer ---
        self.use_lewm_vit = lewm_cfg.get('use_lewm_vit', False)
        if self.use_lewm_vit:
            self.observer = ViTObserver(
                state_key=config.task.state_key,
                image_keys=config.task.image_keys,
                resize_shape=config.resize_shape,
                crop_shape=config.crop_shape,
                state_dim=config.task.state_dim,
                tokenize=False,
                vit_model_name=lewm_cfg.get('vit_model_name', 'WinKawaks/vit-small-patch16-224'),
                lewm_checkpoint=lewm_cfg.get('lewm_checkpoint', None),
                frozen_blocks=lewm_cfg.get('frozen_blocks', -1),
                proj_dim=512,
            )
            logger.info(f"[LeWM] ViT observer enabled, frozen_blocks={lewm_cfg.get('frozen_blocks', -1)}")

        # --- SIGReg ---
        self.use_sigreg = lewm_cfg.get('use_sigreg', False)
        if self.use_sigreg:
            self.sigreg = SIGReg(
                knots=lewm_cfg.get('sigreg_knots', 17),
                num_proj=lewm_cfg.get('sigreg_num_proj', 1024),
            )
            self.sigreg_obs_weight = lewm_cfg.get('sigreg_obs_weight', 0.1)
            self.sigreg_act_weight = lewm_cfg.get('sigreg_act_weight', 0.1)
            logger.info(f"[LeWM] SIGReg enabled: obs_w={self.sigreg_obs_weight}, act_w={self.sigreg_act_weight}")

        # --- ARPredictor ---
        self.use_ar_predictor = lewm_cfg.get('use_ar_predictor', False)
        if self.use_ar_predictor:
            ar_cfg = lewm_cfg.get('ar_predictor', {})

            # obs_encoder stays as-is (single-frame: 1550 -> 512)
            # ARPredictor operates on per-frame latents from obs_encoder

            self.action_embedder = ActionEmbedder(
                input_dim=config.task.action_dim,
                emb_dim=self.latent_dim,
            )
            self.ar_predictor = ARPredictor(
                num_frames=config.policy.obs_horizon,
                depth=ar_cfg.get('depth', 2),
                heads=ar_cfg.get('heads', 4),
                mlp_dim=ar_cfg.get('mlp_dim', 1024),
                input_dim=self.latent_dim,
                hidden_dim=ar_cfg.get('hidden_dim', 384),
                output_dim=self.latent_dim,
                dim_head=64,
            )
            self.wm_pred_weight = ar_cfg.get('wm_pred_weight', 0.1)
            logger.info(f"[LeWM] ARPredictor enabled: depth={ar_cfg.get('depth', 2)}, wm_weight={self.wm_pred_weight}")

    def _encode_obs_single(self, batch):
        """Encode single-frame batch through observer + obs_encoder."""
        obs_features = self.observer(batch)
        obs_latents = self.obs_encoder(obs_features)
        return obs_latents

    def _encode_obs_temporal(self, batch):
        """
        Encode multi-frame observations with ARPredictor.
        Returns:
            obs_latents_ar: (B, D) future-aware latent for flow source
            obs_seq: (B, T, D) per-frame latents for WM loss
            last_frame_latents: (B, D) last frame latents (for SIGReg/VITA loss reuse)
        """
        obs_horizon = self.config.policy.obs_horizon
        B = batch[self.config.task.state_key].shape[0]

        per_frame_latents = []
        for t in range(obs_horizon):
            frame_batch = {}
            for key in batch:
                val = batch[key]
                if key in self.config.task.image_keys:
                    frame_batch[key] = val[:, t:t+1]
                elif key == self.config.task.state_key:
                    frame_batch[key] = val[:, t:t+1]
                else:
                    frame_batch[key] = val
            z_t = self._encode_obs_single(frame_batch)
            per_frame_latents.append(z_t)

        obs_seq = torch.stack(per_frame_latents, dim=1)  # (B, T, D)

        if self.config.task.action_key in batch:
            past_actions = batch[self.config.task.action_key][:, :obs_horizon]
            act_emb = self.action_embedder(past_actions)
        else:
            act_emb = torch.zeros(B, obs_horizon, self.latent_dim, device=obs_seq.device)

        predicted = self.ar_predictor(obs_seq, act_emb)
        obs_latents_ar = predicted[:, -1]
        last_frame_latents = per_frame_latents[-1]

        return obs_latents_ar, obs_seq, last_frame_latents

    def _encode_actions(self, gt_actions):
        """Encode actions once, return latents (and posterior if VAE)."""
        with torch.no_grad() if self.freeze_action_encoder else torch.enable_grad():
            if self.use_action_vae:
                action_posterior, action_latents = self.action_encoder(gt_actions, deterministic=not self.training)
                return action_latents, action_posterior
            else:
                action_latents = self.action_encoder(gt_actions)
                return action_latents, None

    def compute_loss(self, batch):
        """
        Optimized loss computation: each encoder called only ONCE.

        Observer calls:
          - Without ARPredictor: 1x (for VITA loss + SIGReg reuse)
          - With ARPredictor: T x (one per frame, no redundancy)
        Action encoder: 1x (reused by VITA loss + SIGReg)
        """
        gt_actions = batch[self.config.task.action_key]
        batch_size = gt_actions.shape[0]
        metrics = {}

        # === Encode observations ONCE ===
        if self.use_ar_predictor and self.config.policy.obs_horizon > 1:
            obs_latents_ar, obs_seq, obs_latents = self._encode_obs_temporal(batch)
        else:
            obs_latents = self._encode_obs_single(batch)

        # === Encode actions ONCE ===
        action_latents, action_posterior = self._encode_actions(gt_actions)

        # === VITA flow matching loss (using cached obs_latents & action_latents) ===
        flow_loss, fm_metrics = self.FM.compute_loss(
            self.flow_net, target=action_latents, start=obs_latents,
        )
        loss = flow_loss
        metrics['flow_loss'] = flow_loss.item()

        # Contrastive (enc)
        if self.enc_contrastive_weight > 0:
            from flare.policies.vita.vita_policy import compute_contrastive_loss
            contrastive_loss = compute_contrastive_loss(
                obs_latents.view(batch_size, -1), action_latents.view(batch_size, -1),
            )
            loss += self.enc_contrastive_weight * contrastive_loss
            metrics['enc_contrastive_loss'] = contrastive_loss.item()

        # Action VAE KL
        if not self.freeze_action_encoder and self.use_action_vae and self.action_kl_weight > 0 and action_posterior is not None:
            action_kl_loss = action_posterior.kl().mean()
            loss += self.action_kl_weight * action_kl_loss
            metrics['action_kl_loss'] = action_kl_loss.item()

        # Flow decode + reconstruction
        if not (self.freeze_action_encoder and self.freeze_action_decoder):
            if self.config.policy.vita.decode_flow_latents and not self.freeze_action_encoder and not self.freeze_action_decoder:
                action_latents_pred = self.FM.sample(
                    self.flow_net,
                    shape=(batch_size, self.latent_dim),
                    device=obs_latents.device,
                    start=obs_latents,
                    num_steps=self.num_sampling_steps,
                )

                if self.config.policy.vita.consistency_weight > 0:
                    consistency_loss = F.mse_loss(action_latents_pred, action_latents)
                    loss += self.config.policy.vita.consistency_weight * consistency_loss
                    metrics['consistency_loss'] = consistency_loss.item()

                if self.flow_contrastive_weight > 0:
                    from flare.policies.vita.vita_policy import compute_contrastive_loss
                    contrastive_loss = compute_contrastive_loss(
                        obs_latents.view(batch_size, -1), action_latents_pred.view(batch_size, -1),
                    )
                    loss += self.flow_contrastive_weight * contrastive_loss
                    metrics['flow_contrastive_loss'] = contrastive_loss.item()

                if self.flow_action_recon_weight > 0 and not self.freeze_action_decoder:
                    actions_recon = self.action_decoder(action_latents_pred)
                    action_recon_loss = self.recon_loss_fn(actions_recon, gt_actions)
                    loss += self.flow_action_recon_weight * action_recon_loss
                    metrics['flow_action_recon_loss'] = action_recon_loss.item()

            # Enc reconstruction
            if self.enc_action_recon_weight > 0 and not self.freeze_action_decoder:
                actions_recon = self.action_decoder(action_latents)
                action_recon_loss = self.recon_loss_fn(actions_recon, gt_actions)
                loss += self.enc_action_recon_weight * action_recon_loss
                metrics['enc_action_recon_loss'] = action_recon_loss.item()

        # === LeWM: ARPredictor WM loss (uses cached obs_seq) ===
        if self.use_ar_predictor and self.config.policy.obs_horizon > 1:
            if self.wm_pred_weight > 0 and obs_seq.shape[1] > 1:
                past_actions = batch[self.config.task.action_key][:, :self.config.policy.obs_horizon]
                act_emb = self.action_embedder(past_actions)
                pred_next = self.ar_predictor(obs_seq[:, :-1], act_emb[:, :-1])
                target_next = obs_seq[:, 1:].detach()
                wm_loss = F.mse_loss(pred_next, target_next)
                loss = loss + self.wm_pred_weight * wm_loss
                metrics['wm_pred_loss'] = wm_loss.item()

        # === LeWM: SIGReg (uses cached obs_latents & action_latents, NO re-encoding) ===
        if self.use_sigreg:
            sigreg_obs = self.sigreg(obs_latents)
            sigreg_act = self.sigreg(action_latents)
            loss = loss + self.sigreg_obs_weight * sigreg_obs + self.sigreg_act_weight * sigreg_act
            metrics['sigreg_obs'] = sigreg_obs.item()
            metrics['sigreg_act'] = sigreg_act.item()

        return loss, metrics

    def generate_actions(self, batch):
        """Override to use ARPredictor-enhanced obs_latents when available."""
        if self.use_ar_predictor and self.config.policy.obs_horizon > 1:
            obs_latents, _ = self._encode_obs_temporal(batch)
            batch_size = obs_latents.shape[0]

            action_latents_pred = self.FM.sample(
                self.flow_net,
                shape=(batch_size, self.latent_dim),
                device=obs_latents.device,
                start=obs_latents,
                num_steps=self.num_sampling_steps,
            )

            with torch.no_grad() if self.freeze_action_decoder else torch.enable_grad():
                actions_pred = self.action_decoder(action_latents_pred)
            return actions_pred
        else:
            return super().generate_actions(batch)

    def get_optimizer(self):
        """Separate lr for ViT backbone and ARPredictor."""
        if not self.use_lewm_vit:
            return super().get_optimizer()

        vit_params = list(self.observer.vit.parameters())
        vit_ids = set(id(p) for p in vit_params)
        other_params = [p for p in self.parameters() if id(p) not in vit_ids and p.requires_grad]
        trainable_vit = [p for p in vit_params if p.requires_grad]

        param_groups = [{'params': other_params, 'lr': self.config.optimizer_lr}]
        if trainable_vit:
            param_groups.append({'params': trainable_vit, 'lr': self.config.optimizer_lr_backbone})

        return torch.optim.AdamW(
            param_groups,
            betas=self.config.optimizer_betas,
            eps=self.config.optimizer_eps,
            weight_decay=self.config.optimizer_weight_decay,
        )
