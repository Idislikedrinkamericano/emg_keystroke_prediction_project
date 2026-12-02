"""Replay the full-data learning-rate schedule by optimizer updates."""

import math

from torch.optim.lr_scheduler import LRScheduler


class ReferenceEpochLR(LRScheduler):
    """Match the epoch-based LR of the full run on smaller training subsets."""

    def __init__(
        self,
        optimizer,
        updates_per_reference_epoch: int,
        reference_epochs: int,
        warmup_epochs: int,
        warmup_start_lr: float,
        eta_min: float,
    ):
        self.updates_per_reference_epoch = updates_per_reference_epoch
        self.reference_epochs = reference_epochs
        self.warmup_epochs = warmup_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        super().__init__(optimizer)

    def get_lr(self):
        epoch = min(
            self.last_epoch // self.updates_per_reference_epoch, self.reference_epochs
        )
        if epoch < self.warmup_epochs:
            progress = epoch / (self.warmup_epochs - 1)
            return [
                self.warmup_start_lr + progress * (base_lr - self.warmup_start_lr)
                for base_lr in self.base_lrs
            ]
        progress = (epoch - self.warmup_epochs) / (self.reference_epochs - self.warmup_epochs)
        factor = (1 + math.cos(math.pi * progress)) / 2
        return [self.eta_min + factor * (base_lr - self.eta_min) for base_lr in self.base_lrs]
