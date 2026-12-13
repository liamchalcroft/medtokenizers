"""Adversarial loss functions for GAN training."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from beartype import beartype
from jaxtyping import Float

from ...modules.utils import jaxtyped_compile_safe


class Adversarial(nn.Module):
    """Adversarial loss with multiple formulations."""

    def __init__(
        self, loss_type: Literal["hinge", "non_saturating", "vanilla"] = "hinge"
    ):
        super().__init__()
        self.loss_type = loss_type

    @jaxtyped_compile_safe(beartype)
    def discriminator_loss(
        self,
        real_logits: list[Float[torch.Tensor, "..."]],
        fake_logits: list[Float[torch.Tensor, "..."]],
    ) -> Float[torch.Tensor, ""]:
        if not real_logits or not fake_logits:
            # Inputs smaller than the discriminator's receptive field give no scales.
            return _zero_like_any(real_logits, fake_logits)
        if self.loss_type == "hinge":
            real_term, fake_term = (
                (lambda r: F.relu(1.0 - r)),
                (lambda f: F.relu(1.0 + f)),
            )
        elif self.loss_type == "non_saturating":
            real_term, fake_term = (lambda r: F.softplus(-r)), F.softplus
        else:  # vanilla
            real_term = lambda r: F.binary_cross_entropy_with_logits(  # noqa: E731
                r, torch.ones_like(r), reduction="none"
            )
            fake_term = lambda f: F.binary_cross_entropy_with_logits(  # noqa: E731
                f, torch.zeros_like(f), reduction="none"
            )
        return _mean_over_scales(real_term, real_logits) + _mean_over_scales(
            fake_term, fake_logits
        )

    @jaxtyped_compile_safe(beartype)
    def generator_loss(
        self,
        fake_logits: list[Float[torch.Tensor, "..."]],
    ) -> Float[torch.Tensor, ""]:
        if not fake_logits:
            return _zero_like_any(fake_logits)
        if self.loss_type == "hinge":
            return _mean_over_scales(torch.neg, fake_logits)
        if self.loss_type == "non_saturating":
            return _mean_over_scales(lambda f: F.softplus(-f), fake_logits)
        return _mean_over_scales(
            lambda f: F.binary_cross_entropy_with_logits(
                f, torch.ones_like(f), reduction="none"
            ),
            fake_logits,
        )


def _mean_over_scales(term, logits: list[torch.Tensor]) -> torch.Tensor:
    """Mean over discriminator scales of the per-scale mean of ``term(logits)``."""
    return torch.stack([term(x).mean() for x in logits]).mean()


def _zero_like_any(*logit_lists: list[torch.Tensor]) -> torch.Tensor:
    device = next((seq[0].device for seq in logit_lists if seq), None)
    return torch.zeros((), device=device)


class R1Penalty(nn.Module):
    """R1 gradient penalty for discriminator regularization."""

    def __init__(self, weight: float = 10.0):
        super().__init__()
        self.weight = weight

    def forward(
        self,
        real_images: Float[torch.Tensor, "batch channels ..."],
        real_logits: list[Float[torch.Tensor, "..."]],
    ) -> Float[torch.Tensor, ""]:
        grad_penalty: torch.Tensor = torch.tensor(0.0, device=real_images.device)
        for logits in real_logits:
            grad_real = torch.autograd.grad(
                outputs=logits.sum(),
                inputs=real_images,
                create_graph=True,
                retain_graph=True,
            )[0]
            grad_penalty = (
                grad_penalty
                + (grad_real**2).reshape(grad_real.size(0), -1).sum(1).mean()
            )
        return self.weight * grad_penalty / len(real_logits)


class LeCAM(nn.Module):
    """LeCAM regularization for GAN training stability.

    Penalizes divergence between running means of real/fake discriminator logits,
    preventing mode collapse and training oscillation.
    Reference: Tseng et al., "Regularizing Generative Adversarial Networks under
    Limited Data" (CVPR 2021).
    """

    def __init__(self, weight: float = 0.001, decay: float = 0.999):
        super().__init__()
        self.weight = weight
        self.decay = decay
        self.register_buffer("real_mean", torch.tensor(0.0))
        self.register_buffer("fake_mean", torch.tensor(0.0))

    def forward(
        self,
        real_logits: list[Float[torch.Tensor, "..."]],
        fake_logits: list[Float[torch.Tensor, "..."]],
    ) -> Float[torch.Tensor, ""]:
        if not real_logits or not fake_logits:
            return _zero_like_any(real_logits, fake_logits)
        real_mean = torch.stack([r.mean() for r in real_logits]).mean()
        fake_mean = torch.stack([f.mean() for f in fake_logits]).mean()
        self.real_mean.lerp_(real_mean.detach(), 1 - self.decay)
        self.fake_mean.lerp_(fake_mean.detach(), 1 - self.decay)
        lecam = (
            F.relu(real_mean - self.fake_mean).mean()
            + F.relu(self.real_mean - fake_mean).mean()
        )
        return self.weight * lecam
