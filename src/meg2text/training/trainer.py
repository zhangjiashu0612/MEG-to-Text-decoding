"""Training loop.

Built around `accelerate.Accelerator` so the same code runs on CPU, single GPU,
or multi-GPU (DDP) with mixed precision, controlled by `train.amp` in config.
"""
from __future__ import annotations

import logging
import math
import time
from collections import deque
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..data.dataset import MEGTextDataset, collate
from ..models.cwer import CWEREncoder
from ..models.losses import InfoNCELoss

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# LR schedule: linear warmup then cosine decay
# --------------------------------------------------------------------------- #

def cosine_warmup(step: int, total: int, warmup: int, base_lr: float, min_lr_ratio: float = 0.05):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * cos)


# --------------------------------------------------------------------------- #
# Negative sample buffer (cross-batch pool, refreshed each epoch)
# --------------------------------------------------------------------------- #

class NegativeBuffer:
    """Maintains a rolling pool of (D, T) target embeddings for use as extra
    negatives in contrastive loss. Cheap and effective."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._buf: deque[torch.Tensor] = deque(maxlen=capacity)

    def add(self, batch_targets: torch.Tensor) -> None:
        # detach + move to CPU to keep VRAM low
        for i in range(batch_targets.size(0)):
            self._buf.append(batch_targets[i].detach().cpu())

    def sample(self, n: int, device) -> torch.Tensor:
        if not self._buf:
            return torch.empty(0)
        n = min(n, len(self._buf))
        idx = torch.randperm(len(self._buf))[:n].tolist()
        chosen = torch.stack([self._buf[i] for i in idx], dim=0)  # (n, D, T)
        return chosen.to(device, non_blocking=True)


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #

class Trainer:
    def __init__(self, cfg, train_ds: MEGTextDataset, val_ds: MEGTextDataset, n_subjects: int):
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.n_subjects = n_subjects

        # Accelerator handles device placement + AMP
        self.accelerator = Accelerator(
            mixed_precision="fp16" if cfg.train.amp else "no",
            gradient_accumulation_steps=int(cfg.train.gradient_accumulation_steps),
            log_with="wandb" if cfg.logging.use_wandb else None,
            project_dir=str(cfg.paths.log_dir),
        )

        if cfg.logging.use_wandb:
            self.accelerator.init_trackers(
                project_name=cfg.logging.wandb_project,
                config=dict(cfg) if hasattr(cfg, "__iter__") else None,
                init_kwargs={"wandb": {"name": cfg.logging.wandb_run_name}} if cfg.logging.wandb_run_name else None,
            )

        # DataLoaders
        self.train_loader = DataLoader(
            train_ds,
            batch_size=int(cfg.train.batch_size),
            shuffle=True,
            num_workers=int(cfg.train.num_workers),
            pin_memory=bool(cfg.train.pin_memory),
            collate_fn=collate,
            drop_last=True,
            persistent_workers=int(cfg.train.num_workers) > 0,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=int(cfg.train.batch_size),
            shuffle=False,
            num_workers=int(cfg.train.num_workers),
            pin_memory=bool(cfg.train.pin_memory),
            collate_fn=collate,
        )

        # Model
        in_channels = train_ds.n_channels()
        self.model = CWEREncoder(
            in_channels=in_channels,
            n_subjects=n_subjects,
            backbone=cfg.model.backbone,
            hidden_dim=int(cfg.model.hidden_dim),
            embedding_dim=int(cfg.model.embedding_dim),
            n_blocks=int(cfg.model.n_blocks),
            kernel_size=int(cfg.model.kernel_size),
            dilation_growth=int(cfg.model.dilation_growth),
            dropout=float(cfg.model.dropout),
            use_subject_layer=bool(cfg.model.use_subject_layer),
            subject_layer_init=str(cfg.model.subject_layer_init),
            n_heads=int(cfg.model.transformer.n_heads),
            ff_mult=int(cfg.model.transformer.ff_mult),
            n_tx_layers=int(cfg.model.transformer.n_layers),
        )
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        log.info(f"Model: {cfg.model.backbone} | params={n_params/1e6:.2f}M | "
                 f"in_channels={in_channels} | n_subjects={n_subjects}")

        # Optimizer + loss
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(cfg.train.lr),
            weight_decay=float(cfg.train.weight_decay),
            betas=(0.9, 0.95),
        )
        self.criterion = InfoNCELoss(
            temperature=float(cfg.loss.temperature),
            similarity="pearson",
        )

        self.neg_buffer = NegativeBuffer(capacity=int(cfg.loss.n_negatives) * 4)

        # Move everything to device
        self.model, self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )

        # State
        self.best_val_loss = math.inf
        self.epochs_since_best = 0
        self.global_step = 0
        self.total_steps = int(cfg.train.max_epochs) * max(1, len(self.train_loader))
        self.warmup_steps = int(cfg.train.warmup_epochs) * max(1, len(self.train_loader))

    # ------------------------------------------------------------------ #

    def train(self) -> Path | None:
        cfg = self.cfg
        ckpt_dir = Path(cfg.paths.ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(int(cfg.train.max_epochs)):
            t0 = time.time()
            train_metrics = self._run_epoch(epoch, training=True)
            val_metrics = self._run_epoch(epoch, training=False)

            elapsed = time.time() - t0
            log.info(
                f"Epoch {epoch:03d} | "
                f"train_loss {train_metrics['loss']:.4f} | "
                f"val_loss {val_metrics['loss']:.4f} | "
                f"val_top1 {val_metrics.get('top1_acc_inbatch', 0):.3f} | "
                f"val_top5 {val_metrics.get('top5_acc_inbatch', 0):.3f} | "
                f"{elapsed:.1f}s"
            )
            if cfg.logging.use_wandb:
                self.accelerator.log({**{f"train/{k}": v for k, v in train_metrics.items()},
                                       **{f"val/{k}": v for k, v in val_metrics.items()},
                                       "epoch": epoch}, step=self.global_step)

            # Checkpointing on validation loss
            improved = val_metrics["loss"] < self.best_val_loss - 1e-4
            if improved:
                self.best_val_loss = val_metrics["loss"]
                self.epochs_since_best = 0
                self._save_checkpoint(ckpt_dir / "best.pt", epoch=epoch, val_loss=val_metrics["loss"])
            else:
                self.epochs_since_best += 1
            self._save_checkpoint(ckpt_dir / "last.pt", epoch=epoch, val_loss=val_metrics["loss"])

            if self.epochs_since_best >= int(cfg.train.early_stop_patience):
                log.info(f"Early stopping at epoch {epoch} (no improvement for "
                         f"{self.epochs_since_best} epochs).")
                break

        if cfg.logging.use_wandb:
            self.accelerator.end_training()
        return ckpt_dir / "best.pt"

    # ------------------------------------------------------------------ #

    def _run_epoch(self, epoch: int, training: bool) -> dict[str, float]:
        cfg = self.cfg
        model = self.model
        loader = self.train_loader if training else self.val_loader
        model.train(training)

        agg: dict[str, float] = {}
        n_seen = 0

        bar = tqdm(loader, desc=f"{'train' if training else 'val'} {epoch}",
                   disable=not self.accelerator.is_local_main_process,
                   leave=False)
        for step, batch in enumerate(bar):
            meg = batch["meg"]
            tgt = batch["embedding"]
            sid = batch["subject_idx"]

            with self.accelerator.accumulate(model):
                if training:
                    # Pull cross-batch negatives (cross-subject if configured)
                    extra = self.neg_buffer.sample(int(cfg.loss.n_negatives), tgt.device)
                else:
                    extra = None

                pred = model(meg, sid)
                loss, metrics = self.criterion(pred, tgt, extra_negatives=extra)

                if training:
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients and float(cfg.train.grad_clip) > 0:
                        self.accelerator.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                    # Manual LR schedule
                    for g in self.optimizer.param_groups:
                        g["lr"] = cosine_warmup(self.global_step, self.total_steps,
                                                 self.warmup_steps, float(cfg.train.lr))
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                    self.neg_buffer.add(tgt)

            bs = meg.size(0)
            n_seen += bs
            for k, v in metrics.items():
                agg[k] = agg.get(k, 0.0) + float(v.item()) * bs
            bar.set_postfix({k: f"{agg[k]/n_seen:.3f}" for k in ("loss", "top1_acc_inbatch") if k in agg})

            if training and (step % int(cfg.train.log_every_steps) == 0):
                if cfg.logging.use_wandb and self.accelerator.is_local_main_process:
                    self.accelerator.log({f"train_step/{k}": float(v) for k, v in metrics.items()},
                                          step=self.global_step)

        return {k: v / max(1, n_seen) for k, v in agg.items()}

    # ------------------------------------------------------------------ #

    def _save_checkpoint(self, path: Path, *, epoch: int, val_loss: float) -> None:
        if not self.accelerator.is_main_process:
            return
        unwrapped = self.accelerator.unwrap_model(self.model)
        torch.save({
            "model_state": unwrapped.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "config": dict(self.cfg) if hasattr(self.cfg, "__iter__") else None,
            "global_step": self.global_step,
        }, path)
