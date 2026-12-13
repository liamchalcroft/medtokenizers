"""Callback system for extensible training."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
from abc import ABC
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch

if TYPE_CHECKING:
    from .trainer import Trainer

logger = logging.getLogger(__name__)


def _metric_to_float(value: Any) -> float:
    """Convert scalar metric values to Python floats for serialization/comparison."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            value = value.mean()
        return float(value.detach().item())
    return float(value)


def _emit_message(trainer: Any, message: str) -> None:
    """Emit callback output through accelerator.print when available, else stdout."""
    if hasattr(trainer, "accelerator") and hasattr(trainer.accelerator, "print"):
        trainer.accelerator.print(message)
    elif hasattr(trainer, "_log"):
        trainer._log(message)
    else:
        print(message)


class Callback(ABC):
    """Base class for training callbacks.

    Callbacks allow you to inject custom behavior at different points
    during training without modifying the trainer code.
    """

    def on_train_begin(self, trainer: Trainer) -> None:
        """Called at the beginning of training."""
        pass

    def on_train_end(self, trainer: Trainer) -> None:
        """Called at the end of training."""
        pass

    def on_epoch_begin(self, trainer: Trainer, epoch: int) -> None:
        """Called at the beginning of each epoch."""
        pass

    def on_epoch_end(self, trainer: Trainer, epoch: int, metrics: dict) -> None:
        """Called at the end of each epoch."""
        pass

    def on_batch_begin(self, trainer: Trainer, batch: Any, batch_idx: int) -> None:
        """Called at the beginning of each batch."""
        pass

    def on_batch_end(
        self, trainer: Trainer, batch: Any, batch_idx: int, loss: float
    ) -> None:
        """Called at the end of each batch."""
        pass

    def on_validation_begin(self, trainer: Trainer) -> None:
        """Called at the beginning of validation."""
        pass

    def on_validation_end(self, trainer: Trainer, metrics: dict, **kwargs) -> None:
        """Called at the end of validation."""
        pass


def _monitored(callback: Any, metrics: dict) -> Optional[float]:
    """The monitored metric as a float, or None if absent/NaN.

    Warns once per callback if validation ran (some ``val_`` key is present) but
    the monitored key is missing, which usually means a misspelt key such as
    ``val_loss`` vs the loss's ``val_total``.
    """
    raw = metrics.get(callback.monitor)
    if raw is None:
        if any(str(k).startswith("val_") for k in metrics) and not getattr(
            callback, "_warned_missing", False
        ):
            callback._warned_missing = True
            logger.warning(
                "%s: monitored metric %r not in %s",
                type(callback).__name__,
                callback.monitor,
                sorted(metrics),
            )
        return None
    value = _metric_to_float(raw)
    return None if math.isnan(value) else value


class EarlyStopping(Callback):
    """Early stopping callback to stop training when validation loss stops improving."""

    def __init__(
        self, patience: int = 10, min_delta: float = 0.0, monitor: str = "val_loss"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.best_value: Optional[float] = None
        self.wait = 0
        self.stopped_epoch = 0

    def on_epoch_end(self, trainer: Trainer, epoch: int, metrics: dict) -> None:
        current_value = _monitored(self, metrics)
        if current_value is None:
            return

        if self.best_value is None:
            self.best_value = current_value
        elif current_value < self.best_value - self.min_delta:
            self.best_value = current_value
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                trainer.stop_training = True
                logger.info(f"Early stopping triggered at epoch {epoch}")


class Checkpoint(Callback):
    """Save ``<filepath stem>_epoch<N>`` checkpoints when ``monitor`` improves
    (or every epoch if ``save_best_only=False``) and every
    ``save_every_n_epochs`` epochs. With ``keep_last_n``, only the newest
    ``keep_last_n`` checkpoints and the best one are kept on disk."""

    def __init__(
        self,
        filepath: str,
        monitor: str = "val_loss",
        save_best_only: bool = True,
        mode: str = "min",
        verbose: bool = True,
        save_every_n_epochs: Optional[int] = None,
        keep_last_n: Optional[int] = None,
    ):
        if keep_last_n is not None and keep_last_n < 1:
            raise ValueError(f"keep_last_n must be >= 1, got {keep_last_n}")
        self.keep_last_n = keep_last_n
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.verbose = verbose
        self.best_value: Optional[float] = None
        self.save_every_n_epochs = save_every_n_epochs

        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def seed_best(self, value: Optional[float]) -> None:
        """Restore the best monitored value after resuming from a checkpoint."""
        if value is not None and not math.isnan(float(value)):
            self.best_value = float(value)

    def on_epoch_end(self, trainer: Trainer, epoch: int, metrics: dict) -> None:
        current_value = _monitored(self, metrics)

        should_save = False
        if current_value is not None:
            improved = self.best_value is None or (
                current_value < self.best_value
                if self.mode == "min"
                else current_value > self.best_value
            )
            if improved:
                self.best_value = current_value
            should_save = improved or not self.save_best_only

        if should_save:
            self._save(trainer, epoch, metrics, tag="best")

        # Periodic saves happen even on epochs without the monitored metric.
        periodic = (
            not should_save
            and self.save_every_n_epochs is not None
            and (epoch + 1) % self.save_every_n_epochs == 0
        )
        if periodic:
            self._save(trainer, epoch, metrics, tag="periodic")
        if should_save or periodic:
            self._prune(trainer)

    def _prune(self, trainer: Trainer) -> None:
        """Delete this callback's checkpoints except the newest ``keep_last_n``
        and the best by the metric stored in each checkpoint's metadata.json."""
        if self.keep_last_n is None:
            return
        accelerator = getattr(trainer, "accelerator", None)
        if accelerator is not None and not accelerator.is_main_process:
            return
        stem = self.filepath.stem if self.filepath.suffix else self.filepath.name
        pattern = re.compile(rf"^{re.escape(stem)}_epoch(\d+)$")
        found = sorted(
            (int(m.group(1)), d)
            for d in self.filepath.parent.iterdir()
            if (m := pattern.match(d.name))
            and d.is_dir()
            and (d / "metadata.json").is_file()
        )
        keep = {d for _, d in found[-self.keep_last_n :]}
        scored = []
        for _, d in found:
            try:
                metadata = json.loads((d / "metadata.json").read_text())
                value = float(metadata.get("metrics", {}).get(self.monitor))
            except (ValueError, TypeError, OSError):
                continue
            if not math.isnan(value):
                scored.append((value, d))
        if scored:
            keep.add((min(scored) if self.mode == "min" else max(scored))[1])
        for _, d in found:
            if d not in keep:
                shutil.rmtree(d)
                if self.verbose:
                    _emit_message(trainer, f"Pruned checkpoint {d}")

    def _save(self, trainer: Trainer, epoch: int, metrics: dict, tag: str = "") -> None:
        """Save a checkpoint to disk.

        Args:
            trainer: Trainer instance
            epoch: Current epoch number
            metrics: Epoch metrics dict
            tag: Label for verbose output ('best', 'periodic', etc.)
        """
        metrics_payload = {k: _metric_to_float(v) for k, v in metrics.items()}
        checkpoint_stem = (
            self.filepath.stem if self.filepath.suffix else self.filepath.name
        )

        if hasattr(trainer, "save_checkpoint"):
            checkpoint_path = self.filepath.parent / f"{checkpoint_stem}_epoch{epoch}"
            trainer.save_checkpoint(
                str(checkpoint_path),
                metadata={"metrics": metrics_payload},
            )
        else:
            checkpoint_path = (
                self.filepath.parent / f"{checkpoint_stem}_epoch{epoch}.pt"
            )
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": trainer.model.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "metrics": metrics_payload,
            }
            torch.save(checkpoint, checkpoint_path)
        if self.verbose:
            label = f" ({tag})" if tag else ""
            _emit_message(trainer, f"Saved checkpoint{label} to {checkpoint_path}")


class LRScheduler(Callback):
    """Learning rate scheduling."""

    def __init__(
        self,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        monitor: str = "val_loss",
    ):
        self.scheduler = scheduler
        self.monitor = monitor  # used by ReduceLROnPlateau only

    def on_epoch_end(self, trainer: Trainer, epoch: int, metrics: dict) -> None:
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            value = _monitored(self, metrics)
            if value is not None:
                self.scheduler.step(value)
        else:
            self.scheduler.step()


class Logger(Callback):
    """Log training progress."""

    def __init__(self, print_every: int = 10):
        self.print_every = print_every
        self.batch_losses = []

    def on_batch_end(
        self, trainer: Trainer, batch: Any, batch_idx: int, loss: float
    ) -> None:
        self.batch_losses.append(loss)
        if (batch_idx + 1) % self.print_every == 0:
            avg_loss = sum(self.batch_losses[-self.print_every :]) / len(
                self.batch_losses[-self.print_every :]
            )
            _emit_message(trainer, f"Batch {batch_idx + 1}: Loss = {avg_loss:.4f}")

    def on_epoch_end(self, trainer: Trainer, epoch: int, metrics: dict) -> None:
        if metrics:
            metrics_str = " | ".join(
                [f"{k}: {_metric_to_float(v):.4f}" for k, v in metrics.items()]
            )
            _emit_message(trainer, f"Epoch {epoch}: {metrics_str}")
        else:
            _emit_message(trainer, f"Epoch {epoch}")
        self.batch_losses = []


class ReconstructionLogger(Callback):
    """Log reconstruction samples to wandb."""

    def __init__(self, num_samples: int = 4, every_n_epochs: int = 1):
        self.num_samples = num_samples
        self.every_n_epochs = every_n_epochs

    def on_validation_end(
        self, trainer: Trainer, metrics: dict, batch: Any = None, **kwargs
    ) -> None:
        if trainer.current_epoch % self.every_n_epochs != 0:
            return
        if batch is None:
            return
        if not trainer.accelerator.is_main_process:
            return

        try:
            import numpy as np
            import wandb
        except ImportError:
            return

        images = batch
        if isinstance(images, dict):
            images = images["image"]
        elif isinstance(images, (list, tuple)):
            images = images[0]
        images = images[: self.num_samples].to(trainer.accelerator.device)

        trainer.model.eval()
        with torch.no_grad():
            output = trainer.model(images)
            if isinstance(output, dict):
                recons = output["reconstructions"]
            else:
                recons = output.reconstructions

        images_np = images.cpu().float().numpy()
        recons_np = recons.cpu().float().numpy()

        def _normalize_slice(x: Any) -> Any:
            x_min = x.min()
            x_max = x.max()
            denom = x_max - x_min
            if denom < 1e-8:
                return np.zeros_like(x)
            return (x - x_min) / (denom + 1e-8)

        log_images = []
        for i in range(min(self.num_samples, images_np.shape[0])):
            img = images_np[i, 0]
            rec = recons_np[i, 0]

            # 3D volumes: log the middle slice. 2D images: log full frame.
            if img.ndim >= 3:
                mid_slice = img.shape[0] // 2
                img_slice = img[mid_slice]
                rec_slice = rec[mid_slice]
            else:
                img_slice = img
                rec_slice = rec

            # Defensive handling for unexpected 1D shapes
            img_slice = np.atleast_2d(img_slice)
            rec_slice = np.atleast_2d(rec_slice)
            diff_slice = np.abs(img_slice - rec_slice)

            img_slice = _normalize_slice(img_slice)
            rec_slice = _normalize_slice(rec_slice)
            diff_slice = _normalize_slice(diff_slice)

            combined = np.concatenate([img_slice, rec_slice, diff_slice], axis=1)
            log_images.append(
                wandb.Image(combined, caption=f"Sample {i}: input | recon | diff")
            )

        trainer.accelerator.log(
            {"reconstructions": log_images}, step=trainer.global_step
        )
