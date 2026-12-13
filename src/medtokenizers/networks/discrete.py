"""Discrete tokenizers: convolutional encoder/decoder with a VQ, FSQ, RESFSQ or LFQ bottleneck."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
import torch.nn as nn

from medtokenizers.modules.base import BaseTokenizer
from medtokenizers.modules.layers import Decoder, Encoder
from medtokenizers.modules.quant import (
    FSQuantizer,
    LFQuantizer,
    ResidualFSQuantizer,
    VectorQuantizer,
)
from medtokenizers.modules.utils import validate_tensor_input
from medtokenizers.networks._types import NetworkEval
from medtokenizers.networks.continuous import (
    _check_layer_kwargs,
    _default_decoder_blocks,
)

if TYPE_CHECKING:
    from jaxtyping import Float, Int


logger = logging.getLogger(__name__)


QuantizerType = Literal["VQ", "FSQ", "LFQ", "RESFSQ"]


class DiscreteTokenizer(BaseTokenizer):
    """Convolutional encoder/decoder with a quantized bottleneck.

    ``quantizer`` selects :class:`VectorQuantizer` ("VQ"), :class:`FSQuantizer`
    ("FSQ"), :class:`ResidualFSQuantizer` ("RESFSQ", ``num_codebooks`` stages)
    or :class:`LFQuantizer` ("LFQ", with entropy regularisation). The encoder
    output is projected to ``embedding_dim`` channels by ``quant_conv`` before
    quantization. Default ``levels`` are ``[8, 5, 5, 5]`` for FSQ and
    ``[8, 8, 8]`` for RESFSQ. The other layout arguments match
    :class:`~medtokenizers.networks.continuous.ContinuousTokenizer`.

    Example:
        >>> model = DiscreteTokenizer(dim=3, quantizer="FSQ", levels=[8, 5, 5, 5],
        ...                           embedding_dim=4, spatial_compression=4)
        >>> with model.inference_mode():
        ...     indices = model.tokenize(torch.randn(1, 1, 64, 64, 64))  # (1, 16, 16, 16)
        ...     recon = model.detokenize(indices)
    """

    def __init__(
        self,
        dim: int,
        in_channels: int = 1,
        out_channels: int = 1,
        z_channels: int = 4,
        embedding_dim: int = 6,
        channels: int = 64,
        channels_mult: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions: tuple[int, ...] = (),
        dropout: float = 0.0,
        resolution: int = 256,
        spatial_compression: int = 4,
        quantizer: QuantizerType = "RESFSQ",
        use_encoder_mid: bool = False,
        use_output_nonlinearity: bool = False,
        decoder_blocks_per_stage: Optional[list[int]] = None,
        # VQ specific
        num_embeddings: int = 1024,
        beta: float = 0.25,
        use_norm: bool = False,
        use_ema: bool = False,
        ema_decay: float = 0.99,
        # FSQ specific
        levels: list[int] | None = None,
        # RESFSQ specific
        num_codebooks: int = 1,
        # LFQ specific
        codebook_size: Optional[int] = None,
        codebook_dim: Optional[int] = None,
        entropy_loss_weight: float = 0.1,
        commitment_loss_weight: float = 0.25,
        quant_temp: float = 0.01,
        name: str = "DiscreteTokenizer",
        **kwargs: Any,
    ) -> None:
        super().__init__(dim=dim, name=name)
        _check_layer_kwargs(kwargs, type(self).__name__)
        if quantizer not in ["VQ", "FSQ", "LFQ", "RESFSQ"]:
            raise ValueError(f"quantizer must be VQ/FSQ/LFQ/RESFSQ, got {quantizer}")
        decoder_blocks_per_stage = _default_decoder_blocks(
            decoder_blocks_per_stage, channels_mult, num_res_blocks
        )
        if levels is None:
            levels = [8, 5, 5, 5] if quantizer == "FSQ" else [8, 8, 8]

        # Store config for serialization
        self.config = {
            "dim": dim,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "z_channels": z_channels,
            "embedding_dim": embedding_dim,
            "channels": channels,
            "channels_mult": list(channels_mult),
            "num_res_blocks": num_res_blocks,
            "attn_resolutions": list(attn_resolutions),
            "dropout": dropout,
            "resolution": resolution,
            "spatial_compression": spatial_compression,
            "quantizer": quantizer,
            "use_encoder_mid": use_encoder_mid,
            "use_output_nonlinearity": use_output_nonlinearity,
            "decoder_blocks_per_stage": decoder_blocks_per_stage,
            "num_embeddings": num_embeddings,
            "beta": beta,
            "use_norm": use_norm,
            "use_ema": use_ema,
            "ema_decay": ema_decay,
            "levels": list(levels),
            "num_codebooks": num_codebooks,
            "codebook_size": codebook_size,
            "codebook_dim": codebook_dim,
            "entropy_loss_weight": entropy_loss_weight,
            "commitment_loss_weight": commitment_loss_weight,
            "quant_temp": quant_temp,
            "name": name,
        }
        self.config.update(kwargs)

        self.embedding_dim = embedding_dim
        self.spatial_compression = spatial_compression
        self.quantizer_type = quantizer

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
        layer_kwargs.update(kwargs)

        # Validate that spatial_compression divides resolution evenly
        # This prevents silent shape mismatches during forward pass
        if resolution % spatial_compression != 0:
            raise ValueError(
                f"Resolution {resolution}x{resolution} is not divisible by "
                f"spatial_compression={spatial_compression}. Expected latent size would be "
                f"({resolution // spatial_compression}x{resolution // spatial_compression}) but this causes "
                f"shape mismatch with target. Use compression that divides resolution evenly "
                f"(powers of 2: 1, 2, 4, 8, 16)."
            )

        # Build encoder and decoder
        self.encoder = Encoder(dim=dim, z_channels=z_channels, **layer_kwargs)
        self.decoder = Decoder(dim=dim, z_channels=z_channels, **layer_kwargs)

        # Latent projection layers (1x1 convs)
        conv_class = nn.Conv2d if dim == 2 else nn.Conv3d
        self.quant_conv = conv_class(z_channels, embedding_dim, kernel_size=1)
        self.post_quant_conv = conv_class(embedding_dim, z_channels, kernel_size=1)

        # Initialize quantizer based on type
        self.quantizer = self._build_quantizer(
            quantizer=quantizer,
            dim=dim,
            embedding_dim=embedding_dim,
            num_embeddings=num_embeddings,
            beta=beta,
            use_norm=use_norm,
            use_ema=use_ema,
            ema_decay=ema_decay,
            levels=levels,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            entropy_loss_weight=entropy_loss_weight,
            commitment_loss_weight=commitment_loss_weight,
            quant_temp=quant_temp,
        )

        logger.info(
            "%s (%s): %s parameters", self.name, quantizer, f"{self.num_parameters():,}"
        )

    def _build_quantizer(
        self,
        quantizer: str,
        dim: int,
        embedding_dim: int,
        num_embeddings: int,
        beta: float,
        use_norm: bool,
        use_ema: bool,
        ema_decay: float,
        levels: list[int],
        num_codebooks: int,
        codebook_size: Optional[int],
        codebook_dim: Optional[int],
        entropy_loss_weight: float,
        commitment_loss_weight: float,
        quant_temp: float,
    ) -> nn.Module:
        """Build the appropriate quantizer module."""
        if quantizer == "VQ":
            return VectorQuantizer(
                dim=dim,
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                beta=beta,
                use_norm=use_norm,
                use_ema=use_ema,
                ema_decay=ema_decay,
                reset_unused_codes=use_ema,
            )
        elif quantizer == "FSQ":
            return FSQuantizer(
                embedding_dim=embedding_dim,
                levels=levels,
            )
        elif quantizer == "RESFSQ":
            return ResidualFSQuantizer(
                embedding_dim=embedding_dim,
                levels=levels,
                num_quantizers=num_codebooks,
            )
        elif quantizer == "LFQ":
            if codebook_size is None or codebook_dim is None:
                raise ValueError("LFQ requires codebook_size and codebook_dim")
            return LFQuantizer(
                dim=dim,
                codebook_size=codebook_size,
                codebook_dim=codebook_dim,
                num_codebooks=num_codebooks,
                embedding_dim=embedding_dim,
                entropy_loss_weight=entropy_loss_weight,
                commitment_loss_weight=commitment_loss_weight,
                default_temp=quant_temp,
                entropy_loss=True,
            )
        else:
            raise ValueError(f"Unknown quantizer: {quantizer}")

    def to(self, *args, **kwargs) -> DiscreteTokenizer:
        """Move and/or cast the model, keeping the quantizer dtype in sync.

        The quantizer keeps its own ``dtype`` attribute (used by its numerical
        guards). It is updated *only* when a dtype is actually supplied, so a
        plain device move such as ``model.to("cuda")`` no longer silently resets
        it to ``float32``. A dtype may be passed either positionally
        (``model.to(torch.float16)``) or as the ``dtype`` keyword.

        Args:
            *args: Positional arguments forwarded to :meth:`torch.nn.Module.to`.
            **kwargs: Keyword arguments forwarded to :meth:`torch.nn.Module.to`.

        Returns:
            ``self``, after the move/cast has been applied.
        """
        dtype = kwargs.get("dtype")
        if dtype is None:
            for arg in args:
                if isinstance(arg, torch.dtype):
                    dtype = arg
                    break
        if dtype is not None:
            self.quantizer.dtype = dtype
        return super().to(*args, **kwargs)

    def encode(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> tuple[
        Int[torch.Tensor, "batch *spatial_indices"],
        Float[torch.Tensor, "batch embedding_dim *spatial_compressed"],
        Float[torch.Tensor, "..."],
    ]:
        """Encode ``x`` to ``(indices, quantized_codes, quant_loss)``."""
        validate_tensor_input(x, self.dim, self.config["in_channels"], "encode")

        h = self.encoder(x)
        h = self.quant_conv(h)
        quantized, loss, indices = self.quantizer(h)

        return indices, quantized, loss

    def decode(
        self, quant: Float[torch.Tensor, "batch embedding_dim *spatial_compressed"]
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        """Decode quantized codes ``(B, embedding_dim, *spatial_compressed)``."""
        validate_tensor_input(quant, self.dim, self.embedding_dim, "decode")

        quant = self.post_quant_conv(quant)
        return self.decoder(quant)

    def forward(
        self, input: Float[torch.Tensor, "batch channels *spatial"]
    ) -> dict[str, torch.Tensor] | NetworkEval:
        """Full forward pass: encode -> quantize -> decode.

        During training, returns dict with all outputs for loss computation.
        During evaluation, returns NetworkEval namedtuple.

        Args:
            input: Input tensor

        Returns:
            Training mode (dict):
                - 'reconstructions': Decoded output
                - 'quant_loss': Quantization loss
                - 'quant_info': Discrete indices
                - 'latents': Quantized codes (continuous)

            Eval mode (NetworkEval):
                - reconstructions: Decoded output
                - quant_loss: Quantization loss
                - quant_info: Discrete indices
        """
        indices, quant_codes, quant_loss = self.encode(input)
        reconstructions = self.decode(quant_codes)

        if self.training:
            return {
                "reconstructions": reconstructions,
                "quant_loss": quant_loss,
                "quant_info": indices,
                "latents": quant_codes,
            }

        return NetworkEval(
            reconstructions=reconstructions,
            quant_loss=quant_loss,
            quant_info=indices,
        )

    def tokenize(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Int[torch.Tensor, "batch *spatial_indices"]:
        """Encode input to discrete token indices.

        This is the primary encoding method for inference and storage.
        Returns integer indices that can be stored efficiently or fed
        to autoregressive models.

        Args:
            x: Input tensor

        Returns:
            Discrete indices suitable for storage or sequence modeling
        """
        return self.encode(x)[0]

    def detokenize(
        self,
        indices: Int[torch.Tensor, "batch *spatial_indices"],
        spatial_shape: tuple[int, ...] | None = None,
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        """Decode indices from :meth:`tokenize`.

        Indices whose spatial axes were flattened into one (e.g. ``(B, N)``, or
        ``(B, num_codebooks, N)`` for RESFSQ) need the latent ``spatial_shape``.
        """
        # RESFSQ indices are (B, Q, *spatial), the rest (B, *spatial). VQ and FSQ return channels-last
        # codes, LFQ and RESFSQ channels-first; the layout cannot be inferred from shape when a latent
        # side equals embedding_dim.
        spatial_axis = 2 if self.quantizer_type == "RESFSQ" else 1
        if indices.ndim == spatial_axis + 1 and self.dim > 1:
            if spatial_shape is None:
                raise ValueError(
                    "spatial_shape is required to detokenize flattened indices. "
                    "This prevents incorrect assumptions about spatial dimensions "
                    "for anisotropic volumes (e.g., medical images with non-cubic shapes)."
                )
            indices = indices.unflatten(spatial_axis, tuple(spatial_shape))

        quant = self.quantizer.indices_to_codes(indices)
        if self.quantizer_type in ("VQ", "FSQ"):
            quant = quant.movedim(-1, 1)
        quant = self.post_quant_conv(quant)
        return self.decoder(quant)

    def get_latent_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Index shape ``(B, *spatial // spatial_compression)``; RESFSQ adds a
        ``num_codebooks`` axis after the batch axis."""
        spatial = tuple(s // self.spatial_compression for s in input_shape[2:])
        if self.quantizer_type == "RESFSQ":
            return (input_shape[0], self.quantizer.num_quantizers, *spatial)
        return (input_shape[0], *spatial)

    def get_codebook_size(self) -> int:
        """Get the total vocabulary size.

        Returns:
            Number of discrete codes in vocabulary
        """
        return self.quantizer.get_codebook_size()

    @torch.inference_mode()
    def reconstruct(
        self,
        x: torch.Tensor,
        roi_size: tuple[int, ...] | Optional[int] = None,
        overlap: float = 0.0,
        sw_batch_size: int = 1,
    ) -> torch.Tensor:
        """:meth:`BaseTokenizer.reconstruct` restricted to ``overlap=0``."""
        if roi_size is not None and overlap > 0.0:
            raise ValueError(
                f"Discrete tokenizers require overlap=0.0 (got {overlap}). "
                "Use continuous tokenizer for overlapping reconstruction."
            )
        return super().reconstruct(
            x, roi_size=roi_size, overlap=overlap, sw_batch_size=sw_batch_size
        )
