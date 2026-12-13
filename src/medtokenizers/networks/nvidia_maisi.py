# Copyright 2026 Liam Chalcroft
# SPDX-License-Identifier: Apache-2.0
#
# This file interoperates with NVIDIA MAISI / MONAI AutoencoderKlMaisi
# (https://github.com/Project-MONAI/MONAI), licensed under the Apache License 2.0.
# convert_nvidia_weights converts published NVIDIA MAISI checkpoints (no encoder mid
# blocks, decoder_blocks_per_stage [2, 2, 0], separate quant_conv_mu / quant_conv_log_sigma)
# into this library's state dict.
# See THIRD_PARTY_NOTICES.md for details.
"""Convert NVIDIA MAISI VAE checkpoints to the ContinuousTokenizer layout.

Used by ``scripts/convert_maisi_to_hf.py``; load the result with
:class:`medtokenizers.MAISITokenizer`.
"""

from __future__ import annotations

from collections import OrderedDict


def convert_nvidia_weights(nvidia_state: dict) -> dict:
    """Map MONAI ``AutoencoderKlMaisi`` keys to MAISITokenizer keys.

    Keys not present in ``nvidia_state`` are skipped silently.
    """
    new_state = OrderedDict()

    for suffix in ["weight", "bias"]:
        old_key = f"encoder.blocks.0.conv.conv.{suffix}"
        new_key = f"encoder.conv_in.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for block_idx, (level, block_num) in [(1, (0, 0)), (2, (0, 1))]:
        _convert_resblock(
            nvidia_state,
            new_state,
            f"encoder.blocks.{block_idx}",
            f"encoder.down.{level}.block.{block_num}",
        )

    for suffix in ["weight", "bias"]:
        old_key = f"encoder.blocks.3.conv.conv.conv.{suffix}"
        new_key = f"encoder.down.0.downsample.conv.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for block_idx, (level, block_num) in [(4, (1, 0)), (5, (1, 1))]:
        _convert_resblock(
            nvidia_state,
            new_state,
            f"encoder.blocks.{block_idx}",
            f"encoder.down.{level}.block.{block_num}",
        )

    for suffix in ["weight", "bias"]:
        old_key = f"encoder.blocks.6.conv.conv.conv.{suffix}"
        new_key = f"encoder.down.1.downsample.conv.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for block_idx, (level, block_num) in [(7, (2, 0)), (8, (2, 1))]:
        _convert_resblock(
            nvidia_state,
            new_state,
            f"encoder.blocks.{block_idx}",
            f"encoder.down.{level}.block.{block_num}",
        )

    for suffix in ["weight", "bias"]:
        old_key = f"encoder.blocks.9.{suffix}"
        new_key = f"encoder.norm_out.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for suffix in ["weight", "bias"]:
        old_key = f"encoder.blocks.10.conv.conv.{suffix}"
        new_key = f"encoder.conv_out.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for suffix in ["weight", "bias"]:
        for src, dst in [
            ("quant_conv_mu.conv", "quant_conv_mu"),
            ("quant_conv_log_sigma.conv", "quant_conv_log_sigma"),
            ("post_quant_conv.conv", "post_quant_conv"),
        ]:
            old_key = f"{src}.{suffix}"
            new_key = f"{dst}.{suffix}"
            if old_key in nvidia_state:
                new_state[new_key] = nvidia_state[old_key]

    for suffix in ["weight", "bias"]:
        old_key = f"decoder.blocks.0.conv.conv.{suffix}"
        new_key = f"decoder.conv_in.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    _convert_resblock(
        nvidia_state, new_state, "decoder.blocks.1", "decoder.mid.block_1"
    )
    _convert_resblock(
        nvidia_state, new_state, "decoder.blocks.2", "decoder.mid.block_2"
    )

    for suffix in ["weight", "bias"]:
        old_key = f"decoder.blocks.3.conv.conv.conv.{suffix}"
        new_key = f"decoder.up.2.upsample.conv.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for block_idx, (level, block_num) in [(4, (1, 0)), (5, (1, 1))]:
        _convert_resblock(
            nvidia_state,
            new_state,
            f"decoder.blocks.{block_idx}",
            f"decoder.up.{level}.block.{block_num}",
        )

    for suffix in ["weight", "bias"]:
        old_key = f"decoder.blocks.6.conv.conv.conv.{suffix}"
        new_key = f"decoder.up.1.upsample.conv.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for block_idx, (level, block_num) in [(7, (0, 0)), (8, (0, 1))]:
        _convert_resblock(
            nvidia_state,
            new_state,
            f"decoder.blocks.{block_idx}",
            f"decoder.up.{level}.block.{block_num}",
        )

    for suffix in ["weight", "bias"]:
        old_key = f"decoder.blocks.9.{suffix}"
        new_key = f"decoder.norm_out.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    for suffix in ["weight", "bias"]:
        old_key = f"decoder.blocks.10.conv.conv.{suffix}"
        new_key = f"decoder.conv_out.{suffix}"
        if old_key in nvidia_state:
            new_state[new_key] = nvidia_state[old_key]

    return new_state


def _convert_resblock(src: dict, dst: dict, src_prefix: str, dst_prefix: str):
    mappings = [
        ("norm1.weight", "norm1.weight"),
        ("norm1.bias", "norm1.bias"),
        ("conv1.conv.conv.weight", "conv1.weight"),
        ("conv1.conv.conv.bias", "conv1.bias"),
        ("norm2.weight", "norm2.weight"),
        ("norm2.bias", "norm2.bias"),
        ("conv2.conv.conv.weight", "conv2.weight"),
        ("conv2.conv.conv.bias", "conv2.bias"),
        ("nin_shortcut.conv.conv.weight", "nin_shortcut.weight"),
        ("nin_shortcut.conv.conv.bias", "nin_shortcut.bias"),
    ]
    for src_suffix, dst_suffix in mappings:
        src_key = f"{src_prefix}.{src_suffix}"
        dst_key = f"{dst_prefix}.{dst_suffix}"
        if src_key in src:
            dst[dst_key] = src[src_key]


__all__: list[str] = []
