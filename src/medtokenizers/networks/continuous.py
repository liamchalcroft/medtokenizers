"""Continuous latent tokenizers (VAE / deterministic AE)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
import torch.nn as nn

from medtokenizers.modules.base import BaseTokenizer
from medtokenizers.modules.distributions import (
    GaussianDistribution,
    IdentityDistribution,
)
from medtokenizers.modules.layers import Decoder, Encoder
from medtokenizers.modules.utils import validate_tensor_input
from medtokenizers.networks._types import NetworkEval

if TYPE_CHECKING:
    from jaxtyping import Float


FormulationType = Literal["VAE", "AE"]


class ContinuousTokenizer(BaseTokenizer):
    """Convolutional VAE or autoencoder with a continuous latent.

    With ``formulation="VAE"`` the encoder predicts a mean and log-variance
    (clamped to [-30, 20]); a latent is sampled in training mode and the mean is
    used in eval mode. ``forward`` returns a per-sample KL in ``kl_loss``.
    With ``separate_quant_conv=True`` (default, MAISI layout) the mean and
    log-variance come from two 1x1 convs (``quant_conv_mu`` /
    ``quant_conv_log_sigma``; the latter outputs a log-variance, as in MONAI);
    otherwise one conv produces both. ``formulation="AE"`` is deterministic.

    Args:
        dim: 2 or 3.
        z_channels: Encoder output / decoder input channels.
        z_factor: Encoder output multiplier when ``separate_quant_conv`` is off
            (default 2 for VAE, 1 for AE).
        latent_channels: Channels of the latent returned by :meth:`tokenize`.
        channels, channels_mult, num_res_blocks, attn_resolutions, dropout,
            resolution, spatial_compression: Encoder/decoder layout, see
            :class:`~medtokenizers.modules.layers.Encoder`.
        decoder_blocks_per_stage: Residual blocks per decoder level; see
            :func:`_default_decoder_blocks` for the default.
        **kwargs: Forwarded to Encoder/Decoder (``patch_size``,
            ``patch_method``, ``voronoi_jitter``, ``use_checkpointing``).

    Example:
        >>> model = ContinuousTokenizer(dim=3, latent_channels=4, spatial_compression=4)
        >>> with model.inference_mode():
        ...     z = model.tokenize(torch.randn(1, 1, 64, 64, 64))  # (1, 4, 16, 16, 16)
        ...     recon = model.detokenize(z)
    """

    def __init__(
        self,
        dim: int,
        in_channels: int = 1,
        out_channels: int = 1,
        z_channels: int = 4,
        z_factor: Optional[int] = None,
        latent_channels: int = 4,
        channels: int = 64,
        channels_mult: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions: tuple[int, ...] = (),
        dropout: float = 0.0,
        resolution: int = 256,
        spatial_compression: int = 4,
        formulation: FormulationType = "VAE",
        use_encoder_mid: bool = False,
        use_output_nonlinearity: bool = False,
        decoder_blocks_per_stage: Optional[list[int]] = None,
        separate_quant_conv: bool = True,
        name: str = "ContinuousTokenizer",
        **kwargs: Any,
    ) -> None:
        super().__init__(dim=dim, name=name)
        _check_layer_kwargs(kwargs, type(self).__name__)
        if formulation not in ["AE", "VAE"]:
            raise ValueError(f"formulation must be 'AE' or 'VAE', got {formulation}")
        decoder_blocks_per_stage = _default_decoder_blocks(
            decoder_blocks_per_stage, channels_mult, num_res_blocks
        )

        # Store config for serialization
        self.config = {
            "dim": dim,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "z_channels": z_channels,
            "z_factor": z_factor,
            "latent_channels": latent_channels,
            "channels": channels,
            "channels_mult": list(channels_mult),
            "num_res_blocks": num_res_blocks,
            "attn_resolutions": list(attn_resolutions),
            "dropout": dropout,
            "resolution": resolution,
            "spatial_compression": spatial_compression,
            "formulation": formulation,
            "use_encoder_mid": use_encoder_mid,
            "use_output_nonlinearity": use_output_nonlinearity,
            "decoder_blocks_per_stage": decoder_blocks_per_stage,
            "separate_quant_conv": separate_quant_conv,
            "name": name,
        }
        self.config.update(kwargs)

        self.latent_channels = latent_channels
        self.spatial_compression = spatial_compression
        self.formulation = formulation
        self.separate_quant_conv = separate_quant_conv and (formulation == "VAE")

        # Prepare kwargs for encoder/decoder
        layer_kwargs = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "channels": channels,
            "channels_mult": channels_mult,
            "num_res_blocks": num_res_blocks,
            "attn_resolutions": attn_resolutions,
            "dropout": dropout,
            "resolution": resolution,
            "spatial_compression": spatial_compression,
            "use_encoder_mid": use_encoder_mid,
            "use_output_nonlinearity": use_output_nonlinearity,
            "decoder_blocks_per_stage": decoder_blocks_per_stage,
        }

        # Validate that spatial_compression divides resolution evenly
        if resolution % spatial_compression != 0:
            raise ValueError(
                f"Resolution {resolution}x{resolution} is not divisible by "
                f"spatial_compression={spatial_compression}. Expected latent size would be "
                f"({resolution // spatial_compression}x{resolution // spatial_compression}) but this causes "
                f"shape mismatch with target. Use compression that divides resolution evenly "
                f"(powers of 2: 1, 2, 4, 8, 16)."
            )
        layer_kwargs.update(kwargs)

        conv_class = nn.Conv2d if dim == 2 else nn.Conv3d

        if self.separate_quant_conv:
            # MAISI-style: encoder outputs z_channels, separate 1x1 convs for mu/sigma
            self.encoder = Encoder(dim=dim, z_channels=z_channels, **layer_kwargs)
            self.quant_conv_mu = conv_class(z_channels, latent_channels, kernel_size=1)
            self.quant_conv_log_sigma = conv_class(
                z_channels, latent_channels, kernel_size=1
            )
            self.quant_conv = None
        else:
            # Standard VAE: encoder outputs 2*z_channels, combined quant_conv
            if z_factor is None:
                z_factor = 2 if formulation == "VAE" else 1
            self.encoder = Encoder(
                dim=dim, z_channels=z_factor * z_channels, **layer_kwargs
            )
            self.quant_conv = conv_class(
                z_factor * z_channels, z_factor * latent_channels, kernel_size=1
            )
            self.quant_conv_mu = None
            self.quant_conv_log_sigma = None

        self.decoder = Decoder(dim=dim, z_channels=z_channels, **layer_kwargs)
        self.post_quant_conv = conv_class(latent_channels, z_channels, kernel_size=1)

        self.distribution = (
            GaussianDistribution() if formulation == "VAE" else IdentityDistribution()
        )

    def encode(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> tuple[
        Float[torch.Tensor, "batch latent_channels *spatial_compressed"],
        tuple[torch.Tensor, ...],
    ]:
        """Encode ``x`` to ``(latent, (kl_loss, extra))``.

        VAE: ``extra`` is ``(mean, logvar)`` and ``kl_loss`` has shape ``(B,)``.
        The latent is sampled, except in eval mode with ``separate_quant_conv``
        where it is the mean.
        AE: ``kl_loss`` and ``extra`` are zeros of shape ``(B, 1)``.
        """
        validate_tensor_input(x, self.dim, self.config["in_channels"], "encode")

        h = self.encoder(x)
        if not self.separate_quant_conv:
            return self.distribution(self.quant_conv(h))
        moments = torch.cat(
            [self.quant_conv_mu(h), self.quant_conv_log_sigma(h)], dim=1
        )
        latent, (kl_loss, extra) = self.distribution(moments)
        if self.formulation == "VAE" and not self.training:
            # The MAISI layout has always used the posterior mean in eval mode.
            latent = extra[0]
        return latent, (kl_loss, extra)

    def decode(
        self, z: Float[torch.Tensor, "batch latent_channels *spatial_compressed"]
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        validate_tensor_input(z, self.dim, self.latent_channels, "decode")
        return self.decoder(self.post_quant_conv(z))

    def forward(
        self, input: Float[torch.Tensor, "batch channels *spatial"]
    ) -> dict[str, torch.Tensor] | NetworkEval:
        """Encode and decode.

        Training mode returns a dict with ``reconstructions``, ``posteriors``,
        ``latent``/``latents`` and, for VAE, ``kl_loss``; eval mode returns
        :class:`NetworkEval`. ``posteriors`` is ``(mean, logvar)`` for VAE and the
        zero placeholders ``(kl, logvar)`` for AE.
        """
        latent, (kl_loss, extra) = self.encode(input)
        reconstructions = self.decode(latent)
        is_vae = self.formulation == "VAE"
        posteriors = extra if is_vae else (kl_loss, extra)

        if self.training:
            out = {
                "reconstructions": reconstructions,
                "posteriors": posteriors,
                "latent": latent,
                "latents": latent,
            }
            if is_vae:
                out["kl_loss"] = kl_loss
            return out

        return NetworkEval(
            reconstructions=reconstructions, posteriors=posteriors, latent=latent
        )

    def tokenize(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Float[torch.Tensor, "batch latent_channels *spatial_compressed"]:
        """Latent for ``x`` (posterior mean in eval mode, a sample in training)."""
        return self.encode(x)[0]

    def get_latent_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Latent shape ``(B, latent_channels, *spatial // spatial_compression)``."""
        spatial = tuple(s // self.spatial_compression for s in input_shape[2:])
        return (input_shape[0], self.latent_channels, *spatial)


# Extra keyword arguments forwarded to Encoder/Decoder.
_LAYER_KWARGS = frozenset(
    {
        "upsample_mode",
        "patch_size",
        "patch_method",
        "voronoi_jitter",
        "use_checkpointing",
    }
)


def _check_layer_kwargs(kwargs: dict, owner: str) -> None:
    unknown = sorted(set(kwargs) - _LAYER_KWARGS)
    if unknown:
        raise TypeError(f"{owner} got unexpected keyword arguments: {unknown}")


def _default_decoder_blocks(
    decoder_blocks_per_stage: Optional[list[int]],
    channels_mult: tuple[int, ...],
    num_res_blocks: int,
) -> list[int]:
    """Default decoder blocks per level.

    Up to three levels this is (a prefix of) MAISI's ``[2, 2, 0]``, independent
    of ``num_res_blocks``, for compatibility with existing configs; deeper models
    use ``num_res_blocks`` per level.
    """
    if decoder_blocks_per_stage is not None:
        return list(decoder_blocks_per_stage)
    if len(channels_mult) <= 3:
        return [2, 2, 0][: len(channels_mult)]
    return [num_res_blocks] * len(channels_mult)
