# Copyright 2026 Liam Chalcroft
# SPDX-License-Identifier: MIT
#
# This file contains code derived from CompVis latent-diffusion / Stable Diffusion
# (https://github.com/CompVis/latent-diffusion), originally licensed under the MIT License.
# The Encoder/Decoder/ResnetBlock/AttnBlock/Upsample/Downsample structure and the
# nonlinearity/Normalize helpers follow that implementation (here generalized to 2D/3D).
# See THIRD_PARTY_NOTICES.md for details.
"""2D/3D convolutional encoder/decoder building blocks.

Convolution weights are created in channels-last layout; call
``model.to(memory_format=torch.channels_last_3d)`` to run activations in the
same layout.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .patch import SpatialCompressor, SpatialDecompressor
from .utils import Normalize, nonlinearity

if TYPE_CHECKING:
    from jaxtyping import Float

# Type alias for spatial dimensions
SpatialDim = Literal[2, 3]


def get_conv(
    dim: SpatialDim,
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    **kwargs,
) -> nn.Module:
    """``nn.Conv2d``/``nn.Conv3d`` with channels-last weights."""
    if dim == 2:
        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, **kwargs
        )
        # Convert to channels_last for optimal cuDNN performance on CUDA
        return conv.to(memory_format=torch.channels_last)
    else:
        conv = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride, padding, **kwargs
        )
        # Convert to channels_last_3d for optimal cuDNN performance
        return conv.to(memory_format=torch.channels_last_3d)


def get_padding(dim: SpatialDim) -> tuple[int, ...]:
    """``F.pad`` padding of one voxel at the end of each spatial axis, so a
    stride-2, kernel-3 conv halves even sizes exactly."""
    # F.pad format: (left, right, top, bottom[, front, back])
    if dim == 2:
        return (0, 1, 0, 1)  # H and W padding
    else:
        return (0, 1, 0, 1, 0, 1)  # D, H, W padding


class Upsample(nn.Module):
    """2x upsampling followed by a 3x3 conv.

    ``mode`` is ``"nearest"`` or ``"linear"`` (bilinear in 2D, trilinear in 3D).
    """

    def __init__(
        self, dim: SpatialDim, in_channels: int, mode: str = "nearest"
    ) -> None:
        super().__init__()
        if mode not in ("nearest", "linear"):
            raise ValueError(f"mode must be 'nearest' or 'linear', got {mode!r}")
        linear = "trilinear" if dim == 3 else "bilinear"
        self._mode = linear if mode == "linear" else mode
        self.conv = get_conv(dim, in_channels, in_channels, 3, 1, 1)
        self.dim = dim
        self._scale_factor: tuple[int, ...] = (2, 2, 2) if dim == 3 else (2, 2)

    def forward(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Float[torch.Tensor, "batch channels *spatial_upsampled"]:
        x = F.interpolate(x, scale_factor=self._scale_factor, mode=self._mode)
        return self.conv(x)


class Downsample(nn.Module):
    """2x downsampling by a stride-2 3x3 conv (asymmetric end padding)."""

    def __init__(self, dim: SpatialDim, in_channels: int) -> None:
        super().__init__()
        # stride=2, no padding (we pad asymmetrically in forward)
        self.conv = get_conv(dim, in_channels, in_channels, 3, 2, 0)
        self.dim = dim
        self._padding = get_padding(dim)

    def forward(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Float[torch.Tensor, "batch channels *spatial_downsampled"]:
        # Asymmetric padding for exact 2x downsampling
        x = F.pad(x, self._padding, mode="constant", value=0)
        return self.conv(x)


class ResnetBlock(nn.Module):
    """Pre-activation residual block:
    ``shortcut(x) + conv2(dropout(act(norm2(conv1(act(norm1(x)))))))``,
    with a 1x1 conv shortcut when the channel count changes."""

    def __init__(
        self,
        *,
        dim: SpatialDim,
        in_channels: int,
        out_channels: Optional[int] = None,
        dropout: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels

        self.norm1 = Normalize(in_channels)
        self.conv1 = get_conv(dim, in_channels, out_channels, 3, 1, 1)
        self.norm2 = Normalize(out_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = get_conv(dim, out_channels, out_channels, 3, 1, 1)

        # Shortcut projection if channel count changes
        self.nin_shortcut = (
            get_conv(dim, in_channels, out_channels, 1, 1, 0)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Float[torch.Tensor, "batch channels_out *spatial"]:
        h = self.norm1(x)
        h = nonlinearity(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return self.nin_shortcut(x) + h


class AttnBlock(nn.Module):
    """Single-head self-attention over all spatial positions, with a residual
    connection. Cost is quadratic in the number of voxels."""

    def __init__(self, dim: SpatialDim, in_channels: int) -> None:
        super().__init__()
        self.norm = Normalize(in_channels)
        self.q = get_conv(dim, in_channels, in_channels, 1, 1, 0)
        self.k = get_conv(dim, in_channels, in_channels, 1, 1, 0)
        self.v = get_conv(dim, in_channels, in_channels, 1, 1, 0)
        self.proj_out = get_conv(dim, in_channels, in_channels, 1, 1, 0)
        self.dim = dim

        # Precompute scale for attention (as plain float to avoid torch.compile graph breaks)
        self.scale: float = in_channels ** (-0.5)

    def forward(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        h_ = self.norm(x)
        q, k, v = self.q(h_), self.k(h_), self.v(h_)

        # Flatten spatial dimensions for attention
        # SDPA requires 4D: (B, num_heads, seq_len, head_dim)
        # We use 1 head with head_dim = channels
        if self.dim == 2:
            b, c, h, w = q.shape
            spatial_shape = (h, w)
            # Reshape to (B, 1, N, C) for attention where N = H*W
            q = q.reshape(b, c, h * w).transpose(1, 2).unsqueeze(1)
            k = k.reshape(b, c, h * w).transpose(1, 2).unsqueeze(1)
            v = v.reshape(b, c, h * w).transpose(1, 2).unsqueeze(1)
        else:
            b, c, h, w, d = q.shape
            spatial_shape = (h, w, d)
            # Reshape to (B, 1, N, C) for attention where N = H*W*D
            q = q.reshape(b, c, h * w * d).transpose(1, 2).unsqueeze(1)
            k = k.reshape(b, c, h * w * d).transpose(1, 2).unsqueeze(1)
            v = v.reshape(b, c, h * w * d).transpose(1, 2).unsqueeze(1)

        # Use PyTorch's SDPA - let it choose the best backend automatically
        h_ = F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        # Reshape back to spatial: (B, 1, N, C) -> (B, C, *spatial)
        h_ = h_.squeeze(1).transpose(1, 2).reshape(b, c, *spatial_shape)
        h_ = self.proj_out(h_)

        return x + h_


class Encoder(nn.Module):
    """Convolutional encoder.

    Level ``i`` has ``num_res_blocks`` residual blocks with
    ``channels * channels_mult[i]`` channels; the first
    ``log2(spatial_compression / patch_size)`` levels end with a 2x downsample.
    Attention follows each block at levels whose resolution is in
    ``attn_resolutions`` (tracked from ``resolution``).

    Keyword-only options in ``kwargs``: ``use_encoder_mid`` (mid res/attn blocks,
    default True; MAISI has none), ``use_output_nonlinearity`` (default True),
    ``patch_size``/``patch_method``/``voronoi_jitter`` (fixed spatial-to-channel
    compression before ``conv_in``, see :class:`SpatialCompressor`).
    ``use_checkpointing`` enables activation checkpointing of residual blocks.
    """

    def __init__(
        self,
        dim: SpatialDim,
        in_channels: int,
        channels: int,
        channels_mult: list[int],
        num_res_blocks: int,
        attn_resolutions: list[int],
        dropout: float,
        resolution: int,
        z_channels: int,
        spatial_compression: int,
        use_checkpointing: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_resolutions = len(channels_mult)
        self.num_res_blocks = num_res_blocks
        self.use_checkpointing = use_checkpointing
        self.dim = dim

        # NVIDIA MAISI encoder doesn't use mid blocks
        self.use_encoder_mid = kwargs.get("use_encoder_mid", True)

        # NVIDIA MAISI doesn't use nonlinearity between norm_out and conv_out
        self.use_output_nonlinearity = kwargs.get("use_output_nonlinearity", True)

        # Optional spatial compression (wavelets, patching)
        patch_size = kwargs.get("patch_size", 1)
        if patch_size > 1:
            self.compressor = SpatialCompressor(
                patch_size,
                kwargs.get("patch_method", "haar"),
                dim,
                resolution=resolution,
                voronoi_jitter=kwargs.get("voronoi_jitter", 0.0),
            )
        else:
            self.compressor = nn.Identity()
        in_channels = in_channels * (patch_size**dim)

        # Calculate number of downsample operations
        self.num_downsamples = int(math.log2(spatial_compression)) - int(
            math.log2(patch_size)
        )

        # Input convolution
        self.conv_in = get_conv(dim, in_channels, channels, 3, 1, 1)

        # Build downsampling blocks
        curr_res = resolution // patch_size
        in_ch_mult = (1,) + tuple(channels_mult)
        self.down = nn.ModuleList()

        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = channels * in_ch_mult[i_level]
            block_out = channels * channels_mult[i_level]

            for _ in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(
                        dim=dim,
                        in_channels=block_in,
                        out_channels=block_out,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(dim, block_in))

            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level < self.num_downsamples:
                down.downsample = Downsample(dim, block_in)
                curr_res = curr_res // 2
            self.down.append(down)

        # Middle blocks (optional - NVIDIA MAISI doesn't use them)
        if self.use_encoder_mid:
            self.mid = nn.Module()
            self.mid.block_1 = ResnetBlock(
                dim=dim, in_channels=block_in, out_channels=block_in, dropout=dropout
            )
            self.mid.attn_1 = (
                AttnBlock(dim, block_in)
                if len(attn_resolutions) > 0 and "mid" in str(attn_resolutions)
                else None
            )
            self.mid.block_2 = ResnetBlock(
                dim=dim, in_channels=block_in, out_channels=block_in, dropout=dropout
            )
        else:
            self.mid = None

        # Output layers
        self.norm_out = Normalize(block_in)
        self.conv_out = get_conv(dim, block_in, z_channels, 3, 1, 1)

    def _checkpoint_forward(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Apply module with optional gradient checkpointing."""
        if self.use_checkpointing and self.training:
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Float[torch.Tensor, "batch z_channels *spatial_compressed"]:
        x = self.compressor(x)

        # Initial convolution
        h = self.conv_in(x)

        # Progressive downsampling
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self._checkpoint_forward(self.down[i_level].block[i_block], h)
                if len(self.down[i_level].attn) > i_block:
                    h = self.down[i_level].attn[i_block](h)

            if i_level < self.num_downsamples:
                h = self.down[i_level].downsample(h)

        # Middle blocks
        if self.mid is not None:
            h = self._checkpoint_forward(self.mid.block_1, h)
            if self.mid.attn_1 is not None:
                h = self.mid.attn_1(h)
            h = self._checkpoint_forward(self.mid.block_2, h)

        # Output
        h = self.norm_out(h)
        if self.use_output_nonlinearity:
            h = nonlinearity(h)
        h = self.conv_out(h)

        return h


class Decoder(nn.Module):
    """Convolutional decoder mirroring :class:`Encoder`.

    Mid blocks are always present. ``decoder_blocks_per_stage`` (in ``kwargs``)
    overrides ``num_res_blocks`` per level, e.g. MAISI's ``[2, 2, 0]``. The
    output is made contiguous for 3D.
    """

    def __init__(
        self,
        dim: SpatialDim,
        out_channels: int,
        channels: int,
        channels_mult: list[int],
        num_res_blocks: int,
        attn_resolutions: list[int],
        dropout: float,
        resolution: int,
        z_channels: int,
        spatial_compression: int,
        use_checkpointing: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_resolutions = len(channels_mult)
        self.num_res_blocks = num_res_blocks
        self.use_checkpointing = use_checkpointing
        self.dim = dim

        # NVIDIA MAISI has different blocks per stage: [2, 2, 0]
        self.decoder_blocks_per_stage = kwargs.get("decoder_blocks_per_stage", None)

        # NVIDIA MAISI doesn't use nonlinearity between norm_out and conv_out
        self.use_output_nonlinearity = kwargs.get("use_output_nonlinearity", True)

        # Optional spatial decompression
        patch_size = kwargs.get("patch_size", 1)
        if patch_size > 1:
            self.decompressor = SpatialDecompressor(
                patch_size,
                kwargs.get("patch_method", "haar"),
                dim,
                resolution=resolution,
                voronoi_jitter=kwargs.get("voronoi_jitter", 0.0),
                out_channels=out_channels,
            )
        else:
            self.decompressor = nn.Identity()
        out_ch = out_channels * (patch_size**dim)

        # Calculate number of upsample operations
        self.num_upsamples = int(math.log2(spatial_compression)) - int(
            math.log2(patch_size)
        )

        # Input convolution (from latent)
        block_in = channels * channels_mult[self.num_resolutions - 1]
        curr_res = (resolution // patch_size) // 2**self.num_upsamples
        self.conv_in = get_conv(dim, z_channels, block_in, 3, 1, 1)

        # Middle blocks (always present in decoder)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            dim=dim, in_channels=block_in, out_channels=block_in, dropout=dropout
        )
        self.mid.attn_1 = (
            AttnBlock(dim, block_in)
            if len(attn_resolutions) > 0 and "mid" in str(attn_resolutions)
            else None
        )
        self.mid.block_2 = ResnetBlock(
            dim=dim, in_channels=block_in, out_channels=block_in, dropout=dropout
        )

        # Build upsampling blocks
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = channels * channels_mult[i_level]

            # Get blocks for this stage (MAISI uses different counts)
            if self.decoder_blocks_per_stage is not None:
                stage_blocks = self.decoder_blocks_per_stage[i_level]
            else:
                stage_blocks = self.num_res_blocks

            for _ in range(stage_blocks):
                block.append(
                    ResnetBlock(
                        dim=dim,
                        in_channels=block_in,
                        out_channels=block_out,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(dim, block_in))

            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level >= (self.num_resolutions - self.num_upsamples):
                up.upsample = Upsample(
                    dim, block_in, mode=kwargs.get("upsample_mode", "nearest")
                )
                curr_res = curr_res * 2
            self.up.insert(0, up)

        # Output layers
        self.norm_out = Normalize(block_in)
        self.conv_out = get_conv(dim, block_in, out_ch, 3, 1, 1)

    def _checkpoint_forward(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Apply module with optional gradient checkpointing."""
        if self.use_checkpointing and self.training:
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(
        self, z: Float[torch.Tensor, "batch z_channels *spatial_compressed"]
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        h = self.conv_in(z)

        # Middle blocks
        h = self._checkpoint_forward(self.mid.block_1, h)
        if self.mid.attn_1 is not None:
            h = self.mid.attn_1(h)
        h = self._checkpoint_forward(self.mid.block_2, h)

        # Progressive upsampling
        for i_level in reversed(range(self.num_resolutions)):
            num_blocks = len(self.up[i_level].block)
            for i_block in range(num_blocks):
                h = self._checkpoint_forward(self.up[i_level].block[i_block], h)
                if len(self.up[i_level].attn) > i_block:
                    h = self.up[i_level].attn[i_block](h)

            if i_level >= (self.num_resolutions - self.num_upsamples):
                h = self.up[i_level].upsample(h)

        # Output
        h = self.norm_out(h)
        if self.use_output_nonlinearity:
            h = nonlinearity(h)
        h = self.conv_out(h)

        h = self.decompressor(h)
        if self.dim == 3:
            h = h.contiguous()

        return h
