# Copyright 2026 Liam Chalcroft
# SPDX-License-Identifier: MIT
#
# This file contains code derived from lucidrains/vector-quantize-pytorch
# (https://github.com/lucidrains/vector-quantize-pytorch), originally licensed under the MIT License.
# The FSQuantizer (bound/quantize/codes_to_indices/indices_to_codes with _levels and _basis
# buffers), ResidualFSQuantizer, and LFQuantizer (binary codebook + entropy regularization)
# follow that implementation, which itself adapts the JAX reference from Mentzer et al.,
# "Finite Scalar Quantization: VQ-VAE Made Simple" (arXiv:2309.15505).
# See THIRD_PARTY_NOTICES.md for details.
"""Quantizers mapping encoder outputs to discrete codes.

Every quantizer's ``forward`` returns ``(codes, loss, indices)``: ``codes`` has
the input's shape (straight-through gradients), ``loss`` is the auxiliary
quantization loss (zeros for FSQ) and ``indices`` are int32.

References:
    van den Oord et al. "Neural Discrete Representation Learning" (VQ-VAE)
    Mentzer et al. "Finite Scalar Quantization: VQ-VAE Made Simple" (FSQ)
    Yu et al. "Language Model Beats Diffusion" (LFQ in MagViT-2)
"""

from __future__ import annotations

from typing import Literal, Optional, overload

import torch
import torch.nn as nn
import torch.nn.functional as F
from beartype import beartype
from einops import pack, rearrange, reduce, unpack
from jaxtyping import Float, Int

from .base import BaseQuantizer
from .utils import entropy, jaxtyped_compile_safe, round_ste


class ResidualFSQuantizer(BaseQuantizer):
    """Residual FSQ: ``num_quantizers`` FSQ stages, each quantizing the residual
    left by the previous ones (``r_i = r_{i-1} - sg(q_i)``); the output is the sum.

    Args:
        levels: FSQ levels shared by every stage, e.g. ``[8, 8, 8]`` (512 codes).
        num_quantizers: Number of residual stages.
        embedding_dim: Channel dimension; linear projections are added when it
            differs from ``len(levels)``.
        share_projections: Use one projection pair for all stages instead of
            one per stage.

    Indices have shape ``(B, num_quantizers, *spatial)``; each entry indexes
    one stage's codebook. ``get_codebook_size`` returns the joint size K**N.

    Example:
        >>> resfsq = ResidualFSQuantizer(levels=[8, 8, 8], num_quantizers=4, embedding_dim=256)
        >>> codes, loss, indices = resfsq(torch.randn(2, 256, 16, 16, 16))
        >>> indices.shape
        torch.Size([2, 4, 16, 16, 16])
    """

    def __init__(
        self,
        levels: list[int],
        num_quantizers: int,
        embedding_dim: Optional[int] = None,
        share_projections: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.dtype = kwargs.get("dtype", torch.float32)
        self.num_quantizers = num_quantizers
        self.levels = levels
        self.share_projections = share_projections

        if (
            share_projections
            and embedding_dim is not None
            and embedding_dim != len(levels)
        ):
            # Create shared projections once
            codebook_dim = len(levels)
            self.shared_project_in = nn.Linear(embedding_dim, codebook_dim)
            self.shared_project_out = nn.Linear(codebook_dim, embedding_dim)
            # Create FSQ layers without individual projections
            self.layers = nn.ModuleList(
                [
                    FSQuantizer(levels=levels, embedding_dim=None)
                    for _ in range(num_quantizers)
                ]
            )
        else:
            self.shared_project_in = None
            self.shared_project_out = None
            self.layers = nn.ModuleList(
                [
                    FSQuantizer(levels=levels, embedding_dim=embedding_dim)
                    for _ in range(num_quantizers)
                ]
            )

    @jaxtyped_compile_safe(beartype)
    def forward(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> tuple[
        Float[torch.Tensor, "batch channels *spatial"],
        Float[torch.Tensor, "batch *spatial"],
        Int[torch.Tensor, "batch num_quantizers *spatial"],
    ]:
        """Quantize ``x`` through all stages; residuals are accumulated in float32."""
        residual = x.float()

        if self.share_projections and self.shared_project_in is not None:
            residual = rearrange(residual, "b c ... -> b ... c")
            residual = self.shared_project_in(residual)
            residual = rearrange(residual, "b ... c -> b c ...")

        quantized_out: torch.Tensor = torch.zeros_like(residual)
        loss_out: torch.Tensor = torch.zeros(
            x.shape[0], *x.shape[2:], device=x.device, dtype=torch.float32
        )

        # Preallocate indices tensor to avoid Python list stack
        # Use int32 for efficient storage (supports vocab up to 2B)
        indices = torch.empty(
            (x.shape[0], self.num_quantizers, *x.shape[2:]),
            device=x.device,
            dtype=torch.int32,
        )

        for idx, layer in enumerate(self.layers):
            # FSQuantizer returns (codes, loss, indices) after standardization
            z, loss, quant_indices = layer(residual)

            # Stop gradient on z when computing residual
            residual = residual - z.detach()
            quantized_out = quantized_out + z
            loss_out = loss_out + loss.squeeze(dim=1)
            indices[:, idx] = quant_indices

        # Apply shared output projection if enabled
        if self.share_projections and self.shared_project_out is not None:
            quantized_out = rearrange(quantized_out, "b c ... -> b ... c")
            quantized_out = self.shared_project_out(quantized_out)
            quantized_out = rearrange(quantized_out, "b ... c -> b c ...")

        # Return order: (codes, loss, indices) for consistency with VQ/LFQ/FSQ
        return quantized_out.to(self.dtype), loss_out.to(self.dtype), indices

    @jaxtyped_compile_safe(beartype)
    def indices_to_codes(
        self, indices_stack: Int[torch.Tensor, "batch num_quantizers *spatial"]
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        """Decode stacked indices back to continuous codes.

        Args:
            indices_stack: Quantization indices from each layer

        Returns:
            Sum of decoded codes from all layers, shape ``(B, C, *spatial)``
        """
        quantized_out: torch.Tensor | int = 0
        for layer, indices in zip(self.layers, indices_stack.transpose(0, 1)):
            # FSQuantizer.indices_to_codes returns (*batch, channels)
            # We need to accumulate in that format, then permute at the end
            quantized_out = quantized_out + layer.indices_to_codes(indices)
        # Move channels from last dimension to position 1: (B, *spatial, C) -> (B, C, *spatial)
        quantized_out = quantized_out.movedim(-1, 1)

        # Apply shared output projection if enabled
        if self.share_projections and self.shared_project_out is not None:
            quantized_out = rearrange(quantized_out, "b c ... -> b ... c")
            quantized_out = self.shared_project_out(quantized_out)
            quantized_out = rearrange(quantized_out, "b ... c -> b c ...")

        return quantized_out

    def get_codebook_size(self) -> int:
        """Get effective codebook size (product of all layer sizes)."""
        return self.layers[0].codebook_size ** len(self.layers)


class FSQuantizer(BaseQuantizer):
    """Finite Scalar Quantization (Mentzer et al., 2023, arXiv:2309.15505).

    Each of ``len(levels)`` channels is bounded with tanh and rounded to one of
    ``levels[i]`` values; the implicit codebook is the Cartesian product, so
    there is no learned codebook and no auxiliary loss (``loss`` is zeros).
    Bounding runs in float32 with autocast disabled.

    Args:
        levels: Number of levels per code channel, each >= 2, e.g.
            ``[8, 5, 5, 5]`` (1000 codes).
        embedding_dim: Input/output channels; linear projections to and from
            ``len(levels)`` are added when it differs.
        num_codebooks, keep_num_codebooks_dim: Only the defaults (1 / ``None``)
            are supported; other values raise ``ValueError``.
        scale: Unused.

    Example:
        >>> fsq = FSQuantizer(levels=[8, 8, 8, 8], embedding_dim=256)
        >>> codes, loss, indices = fsq(torch.randn(2, 256, 16, 16, 16))
        >>> indices.shape
        torch.Size([2, 16, 16, 16])
    """

    def __init__(
        self,
        levels: list[int],
        embedding_dim: Optional[int] = None,
        num_codebooks: int = 1,
        keep_num_codebooks_dim: Optional[bool] = None,
        scale: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if any(level < 2 for level in levels):
            raise ValueError(f"FSQ levels must all be >= 2, got {levels}")
        if num_codebooks != 1 or keep_num_codebooks_dim:
            raise ValueError(
                "FSQuantizer supports only num_codebooks=1 without a kept codebook "
                "dimension; use ResidualFSQuantizer for multiple stages."
            )
        self.dtype = kwargs.get("dtype", torch.float32)

        self.register_buffer("_levels", torch.tensor(levels, dtype=torch.int64))
        # Mixed-radix basis for flattening per-channel levels into one index.
        self.register_buffer(
            "_basis",
            torch.cumprod(torch.tensor([1] + levels[:-1], dtype=torch.int64), dim=0),
        )
        self.register_buffer(
            "_half_width",
            (torch.tensor(levels, dtype=torch.int64) // 2).float(),
        )
        self.scale = scale
        self.num_codebooks = num_codebooks
        self.keep_num_codebooks_dim = False

        self.codebook_dim = len(levels)
        self.effective_codebook_dim = self.codebook_dim
        self.embedding_dim = (
            embedding_dim if embedding_dim is not None else self.codebook_dim
        )

        has_projections = self.embedding_dim != self.codebook_dim
        self.project_in = (
            nn.Linear(self.embedding_dim, self.codebook_dim)
            if has_projections
            else nn.Identity()
        )
        self.project_out = (
            nn.Linear(self.codebook_dim, self.embedding_dim)
            if has_projections
            else nn.Identity()
        )

        self.codebook_size = int(self._levels.prod().item())

    @property
    def implicit_codebook(self) -> torch.Tensor:
        """All ``codebook_size`` codes, shape ``(codebook_size, len(levels))``."""
        with torch.no_grad():
            indices = torch.arange(
                self.codebook_size, device=self._levels.device, dtype=torch.int64
            )
            return self.indices_to_codes(indices, project_out=False)

    def get_codebook_size(self) -> int:
        return self.codebook_size

    def bound(
        self, z: Float[torch.Tensor, "*batch codebook_dim"], eps: float = 1e-3
    ) -> Float[torch.Tensor, "*batch codebook_dim"]:
        """Squash ``z`` with tanh into the rounding range of each channel.

        Even level counts are shifted by half a step so that rounding yields
        exactly ``levels[i]`` values. Computed in float32 with autocast off.
        """
        device_type = "cuda" if z.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            z_f32 = z.float()
            half_l = (self._levels.float() - 1) * (1 + eps) / 2
            offset = torch.where(self._levels % 2 == 0, 0.5, 0.0).float()
            # offset / half_l < 1 for every level >= 2, so atanh is finite.
            shift = (offset / half_l).atanh()
            bounded_input = (z_f32 + shift).clamp(-6.0, 6.0)
            result = bounded_input.tanh() * half_l - offset

        return result.to(z.dtype)

    def quantize(
        self, z: Float[torch.Tensor, "*batch codebook_dim"]
    ) -> Float[torch.Tensor, "*batch codebook_dim"]:
        """Bound, round (straight-through) and rescale to roughly [-1, 1]."""
        quantized = round_ste(self.bound(z))
        return quantized / self._half_width

    def _scale_and_shift(
        self, zhat_normalized: Float[torch.Tensor, "*batch codebook_dim"]
    ) -> Float[torch.Tensor, "*batch codebook_dim"]:
        return (zhat_normalized * self._half_width) + self._half_width

    def _scale_and_shift_inverse(
        self, zhat: Float[torch.Tensor, "*batch codebook_dim"]
    ) -> Float[torch.Tensor, "*batch codebook_dim"]:
        return (zhat - self._half_width) / self._half_width

    def codes_to_indices(
        self, zhat: Float[torch.Tensor, "*batch codebook_dim"]
    ) -> Int[torch.Tensor, "*batch"]:
        """Map quantized codes (output of :meth:`quantize`) to flat int32 indices."""
        zhat_int = self._scale_and_shift(zhat).round().to(torch.int64)
        return (zhat_int * self._basis).sum(dim=-1).to(torch.int32)

    @overload
    def indices_to_codes(
        self, indices: Int[torch.Tensor, "*batch"], project_out: Literal[True] = True
    ) -> Float[torch.Tensor, "*batch embedding_dim"]: ...

    @overload
    def indices_to_codes(
        self, indices: Int[torch.Tensor, "*batch"], project_out: Literal[False]
    ) -> Float[torch.Tensor, "*batch codebook_dim"]: ...

    def indices_to_codes(
        self, indices: Int[torch.Tensor, "*batch"], project_out: bool = True
    ) -> Float[torch.Tensor, "*batch channels"]:
        """Inverse of :meth:`codes_to_indices`. Returns channels-last codes,
        projected to ``embedding_dim`` unless ``project_out=False``."""
        indices = rearrange(indices, "... -> ... 1").to(torch.int64)
        codes_non_centered = (indices // self._basis) % self._levels
        codes = self._scale_and_shift_inverse(codes_non_centered.float())
        if project_out:
            codes = self.project_out(codes)
        return codes.to(self.dtype)

    @jaxtyped_compile_safe(beartype)
    def forward(
        self, z: Float[torch.Tensor, "batch channels *spatial"]
    ) -> tuple[
        Float[torch.Tensor, "batch channels *spatial"],
        Float[torch.Tensor, "batch 1 *spatial"],
        Int[torch.Tensor, "batch *spatial"],
    ]:
        """Quantize a ``(B, C, H, W)`` or ``(B, C, H, W, D)`` tensor.

        Returns ``(codes, zero_loss, indices)`` with ``zero_loss`` of shape
        ``(B, 1, *spatial)`` and ``indices`` of shape ``(B, *spatial)``.
        """
        if z.ndim not in (4, 5):
            raise ValueError(f"Expected 4D or 5D input, got {z.ndim}D")
        if z.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Input channels {z.shape[1]} must match embedding_dim {self.embedding_dim}"
            )

        z_flat, ps = pack([rearrange(z, "b c ... -> b ... c")], "b * c")
        codes = self.quantize(self.project_in(z_flat))
        indices = self.codes_to_indices(codes)
        out = self.project_out(codes)

        out = rearrange(unpack(out, ps, "b * c")[0], "b ... c -> b c ...")
        indices = unpack(indices, ps, "b *")[0]
        zero_loss = torch.zeros(
            (z.shape[0], 1, *z.shape[2:]), device=z.device, dtype=z.dtype
        )
        return out.to(self.dtype), zero_loss, indices


class VectorQuantizer(BaseQuantizer):
    """Vector quantization with a learned codebook (van den Oord et al., 2017).

    Each vector is replaced by its nearest codebook entry (straight-through
    gradients). The loss is ``codebook + beta * commitment``, or only
    ``beta * commitment`` when ``use_ema=True`` (the codebook is then updated as
    an exponential moving average of assigned encoder outputs, not by gradients).

    Args:
        num_embeddings: Codebook size.
        embedding_dim: Code vector dimension (input channels).
        dim: Number of spatial dims of the input: 1 ``(B, C, L)``, 2 or 3.
        beta: Commitment loss weight.
        sane_index_shape: Return indices shaped ``(B, *spatial)``; otherwise flat.
        use_norm: L2-normalise inputs and codes (cosine-similarity matching).
        use_ema: EMA codebook updates.
        ema_decay: EMA decay.
        reset_unused_codes: Re-initialise codes unused for more than
            ``dead_code_threshold`` training batches. Requires ``use_ema``.
        dead_code_threshold: See ``reset_unused_codes``.
    """

    # Chunk size for distance computation. Vectors are processed in chunks of this
    # size to reduce peak memory usage. 32K balances memory efficiency with throughput.
    _DISTANCE_CHUNK_SIZE: int = 32768

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dim: int,
        beta: float = 0.25,
        sane_index_shape: bool = True,
        use_norm: bool = False,
        use_ema: bool = False,
        ema_decay: float = 0.99,
        reset_unused_codes: bool = False,
        dead_code_threshold: int = 100,
        **kwargs,
    ) -> None:
        super().__init__()
        if dim not in (1, 2, 3):
            raise ValueError(
                f"VectorQuantizer.dim must be 1, 2, or 3, got {dim}. "
                "Pass dim=1 for (B,C,L), dim=2 for (B,C,H,W), or dim=3 for (B,C,H,W,D)."
            )
        self.n_e = num_embeddings
        self.e_dim = embedding_dim
        self.beta = beta
        self.use_norm = use_norm
        self.dtype = kwargs.get("dtype", torch.float32)
        self.dim = dim
        self.sane_index_shape = sane_index_shape

        # EMA codebook update settings
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.reset_unused_codes = reset_unused_codes
        self.dead_code_threshold = dead_code_threshold

        # Initialize codebook with small uniform values
        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        if reset_unused_codes and not use_ema:
            raise ValueError(
                "reset_unused_codes=True requires use_ema=True "
                "(dead codes are tracked by the EMA statistics)."
            )

        if use_ema:
            self.embedding.weight.requires_grad = False
            # Both statistics start at zero so that embedding = sum / count is an
            # unbiased running mean of the vectors assigned to each code. Codes that
            # have never been assigned keep their initial weights.
            self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
            self.register_buffer(
                "ema_embed_sum", torch.zeros(num_embeddings, embedding_dim)
            )
            self.register_buffer("batches_since_used", torch.zeros(num_embeddings))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Optionally L2-normalize for cosine similarity matching."""
        if self.use_norm:
            return F.normalize(x, dim=-1)
        return x

    def _find_nearest_embedding(self, z_flattened: torch.Tensor) -> torch.Tensor:
        """Index of the nearest code for each row of ``(N, embedding_dim)`` input,
        computed in chunks to bound the ``N x num_embeddings`` distance matrix."""
        if self.use_norm:
            z_flattened = F.normalize(z_flattened, dim=-1)
            embeddings = F.normalize(self.embedding.weight, dim=-1)
        else:
            embeddings = self.embedding.weight

        n_vectors = z_flattened.shape[0]
        chunk_size = self._DISTANCE_CHUNK_SIZE

        # For small inputs, compute full distance matrix (simpler, same speed)
        if n_vectors <= chunk_size:
            z_sq = z_flattened.pow(2).sum(dim=1, keepdim=True)
            e_sq = embeddings.pow(2).sum(dim=1, keepdim=True).t()
            d = z_sq + e_sq - 2 * z_flattened @ embeddings.t()
            return torch.argmin(d, dim=1)

        # Chunked computation for large inputs
        encoding_indices = torch.empty(
            n_vectors, device=z_flattened.device, dtype=torch.long
        )
        # Pre-compute embedding squared norms (constant across chunks)
        e_sq = embeddings.pow(2).sum(dim=1)  # (K,)

        for start in range(0, n_vectors, chunk_size):
            end = min(start + chunk_size, n_vectors)
            chunk = z_flattened[start:end]

            # ||a - b||² = ||a||² + ||b||² - 2*<a,b>
            z_sq = chunk.pow(2).sum(dim=1)  # (chunk_size,)
            d = z_sq.unsqueeze(1) + e_sq.unsqueeze(0) - 2 * chunk @ embeddings.t()
            encoding_indices[start:end] = torch.argmin(d, dim=1)

        return encoding_indices

    def get_codebook_size(self) -> int:
        """Return number of codebook entries."""
        return self.n_e

    def _update_ema(
        self, z_flattened: torch.Tensor, encoding_indices: torch.Tensor
    ) -> None:
        """EMA codebook update: e_k = EMA(sum of z assigned to k) / EMA(count of k).

        Statistics are all-reduced under torch.distributed so every rank keeps
        the same codebook.
        """
        with torch.no_grad():
            encodings = F.one_hot(encoding_indices, self.n_e).float()
            cluster_size = encodings.sum(dim=0)
            embed_sum = encodings.t() @ z_flattened.float()

            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(cluster_size)
                torch.distributed.all_reduce(embed_sum)

            self.ema_cluster_size.mul_(self.ema_decay).add_(
                cluster_size, alpha=1 - self.ema_decay
            )
            self.ema_embed_sum.mul_(self.ema_decay).add_(
                embed_sum, alpha=1 - self.ema_decay
            )

            # Codes with (almost) no assignment history keep their current weight.
            n = self.ema_cluster_size.unsqueeze(1)
            seen = n > 1e-5
            weight = self.embedding.weight.data
            weight.copy_(
                torch.where(seen, self.ema_embed_sum / n.clamp(min=1e-5), weight)
            )

            used_codes = cluster_size > 0
            self.batches_since_used[used_codes] = 0
            self.batches_since_used[~used_codes] += 1

            if self.reset_unused_codes:
                self._reset_dead_codes(z_flattened)

    def _reset_dead_codes(self, z_flattened: torch.Tensor) -> None:
        """Re-initialise codes unused for ``dead_code_threshold`` batches to random
        encoder outputs from the current batch. Not traceable by torch.compile."""
        if torch.compiler.is_compiling():
            return

        dead_codes = self.batches_since_used > self.dead_code_threshold
        if not dead_codes.any():
            return

        num_dead = int(dead_codes.sum().item())
        num_vectors = z_flattened.size(0)
        device = z_flattened.device
        # Sample with replacement when there are more dead codes than vectors.
        if num_dead <= num_vectors:
            random_indices = torch.randperm(num_vectors, device=device)[:num_dead]
        else:
            random_indices = torch.randint(num_vectors, (num_dead,), device=device)
        new_embeddings = (
            z_flattened[random_indices].detach().to(self.embedding.weight.dtype)
        )

        # Replace dead codes
        dead_indices = dead_codes.nonzero(as_tuple=True)[0]
        self.embedding.weight.data[dead_indices] = new_embeddings

        # Reset EMA stats for these codes
        self.ema_cluster_size.data[dead_indices] = 1.0
        self.ema_embed_sum.data[dead_indices] = new_embeddings
        self.batches_since_used.data[dead_indices] = 0

    def get_codebook_usage(self) -> dict[str, float]:
        """EMA-based usage statistics (all zero unless ``use_ema``).

        Returns ``perplexity`` (exp of the entropy of EMA code counts),
        ``usage_fraction`` (codes with non-negligible EMA count) and
        ``dead_codes`` (codes unused for more than ``dead_code_threshold`` batches).
        """
        if not self.use_ema:
            return {"perplexity": 0.0, "usage_fraction": 0.0, "dead_codes": 0.0}

        # Normalize cluster sizes to get usage distribution
        total = self.ema_cluster_size.sum()
        if total < 1e-5:
            return {
                "perplexity": 0.0,
                "usage_fraction": 0.0,
                "dead_codes": float(self.n_e),
            }

        probs = self.ema_cluster_size / total
        entropy = -(probs * (probs + 1e-10).log()).sum()
        perplexity = entropy.exp().item()

        usage_fraction = (self.ema_cluster_size > 1e-5).float().mean().item()
        dead_codes = (self.batches_since_used > self.dead_code_threshold).sum().item()

        return {
            "perplexity": perplexity,
            "usage_fraction": usage_fraction,
            "dead_codes": dead_codes,
        }

    @jaxtyped_compile_safe(beartype)
    def forward(
        self,
        z: Float[torch.Tensor, "batch channels *spatial"],
        temp: Optional[float] = None,
        rescale_logits: bool = False,
        return_logits: bool = False,
    ) -> tuple[
        Float[torch.Tensor, "batch channels *spatial"],
        Float[torch.Tensor, "batch *spatial_loss"],
        Int[torch.Tensor, "batch *spatial"],
    ]:
        """Quantize ``z`` of shape ``(B, C, *spatial)``.

        ``temp``, ``rescale_logits`` and ``return_logits`` are accepted for call
        compatibility with other quantizers and ignored.
        """
        z = z.movedim(1, -1)  # (B, *spatial, C)
        batch_spatial_shape = z.shape[:-1]
        z_flattened = z.reshape(-1, self.e_dim)

        encoding_indices = self._find_nearest_embedding(z_flattened)
        z_q = self._normalize(self.embedding(encoding_indices).view(z.shape))
        z = self._normalize(z)

        if self.use_ema and self.training and not torch.compiler.is_compiling():
            self._update_ema(z_flattened, encoding_indices)

        # Per-sample losses, reduced over spatial and channel dims.
        reduce_dims = list(range(1, z.ndim))
        commitment_loss = torch.mean(
            (z_q.detach() - z).square(), dim=reduce_dims, keepdim=True
        )
        if self.use_ema:
            loss = self.beta * commitment_loss
        else:
            codebook_loss = torch.mean(
                (z_q - z.detach()).square(), dim=reduce_dims, keepdim=True
            )
            loss = codebook_loss + self.beta * commitment_loss

        z_q = (z + (z_q - z).detach()).movedim(-1, 1)  # straight-through

        if self.sane_index_shape:
            encoding_indices = encoding_indices.view(batch_spatial_shape)

        return z_q.to(self.dtype), loss, encoding_indices.to(torch.int32)

    def indices_to_codes(
        self,
        indices: Int[torch.Tensor, "*batch"],
        shape: tuple[int, ...] | None = None,
    ) -> Float[torch.Tensor, "*batch embedding_dim"]:
        """Alias of :meth:`get_codebook_entry`."""
        return self.get_codebook_entry(indices, shape)

    def get_codebook_entry(
        self,
        indices: Int[torch.Tensor, "*batch"],
        shape: tuple[int, ...] | None = None,
    ) -> Float[torch.Tensor, ...]:
        """Codes for ``indices``, channels-last ``(*indices.shape, embedding_dim)``.

        If ``shape`` (channels-last, e.g. ``(B, H, W, C)``) is given, the codes are
        reshaped to it and returned channels-first.
        """
        z_q = self._normalize(self.embedding(indices))

        if shape is not None:
            z_q = z_q.view(shape).movedim(-1, 1).contiguous()

        return z_q.to(self.dtype)


class LFQuantizer(BaseQuantizer):
    """Lookup-free quantization (Yu et al., 2023, arXiv:2310.05737).

    Each code channel is quantized to its sign (straight-through), so a code is
    a ``codebook_dim``-bit integer. The loss is ``commitment_loss_weight`` times
    the commitment term, plus, if ``entropy_loss``, ``entropy_loss_weight`` times
    (mean per-sample entropy - entropy of the mean code distribution); the
    entropy is estimated on at most ``entropy_sample_size`` vectors.

    Args:
        codebook_size: Codes per codebook; must equal
            ``2 ** (codebook_dim // num_codebooks)``.
        codebook_dim: Total number of binary code channels.
        dim: Spatial dimensionality of the input (2 or 3).
        num_codebooks: Split the code channels into this many independent
            codebooks; indices then gain a trailing ``num_codebooks`` axis.
            Incompatible with ``entropy_loss``.
        embedding_dim: Input/output channels; linear projections to and from
            ``codebook_dim`` are added when it differs.
        default_temp: Softmax temperature for the entropy estimate.
    """

    def __init__(
        self,
        *,
        codebook_size: int,
        codebook_dim: int,
        dim: int,
        num_codebooks: int = 1,
        embedding_dim: Optional[int] = None,
        entropy_loss_weight: float = 0.1,
        commitment_loss_weight: float = 0.25,
        default_temp: float = 0.01,
        entropy_loss: bool = False,
        entropy_sample_size: int = 8192,
        **kwargs,
    ) -> None:
        super().__init__()
        if dim not in (2, 3):
            raise ValueError(
                f"LFQuantizer.dim must be 2 or 3, got {dim}. "
                "Pass dim=2 for 2D (B,C,H,W) or dim=3 for 3D (B,C,H,W,D) inputs."
            )
        if entropy_loss and num_codebooks > 1:
            raise ValueError(
                "LFQuantizer entropy regularization requires num_codebooks == 1, got "
                f"num_codebooks={num_codebooks}. The entropy codebook is single-codebook "
                "by construction (its mask spans the full codebook_dim and its enumerated "
                "codebook has codebook_size entries of codebook_dim bits), so it cannot "
                "match the per-codebook width used when num_codebooks > 1. Either set "
                "num_codebooks=1 or disable entropy_loss."
            )
        if codebook_dim % num_codebooks != 0:
            raise ValueError(
                f"codebook_dim ({codebook_dim}) must be divisible by "
                f"num_codebooks ({num_codebooks})."
            )
        bits_per_codebook = codebook_dim // num_codebooks
        if codebook_size != 2**bits_per_codebook:
            raise ValueError(
                f"codebook_size must be 2 ** (codebook_dim // num_codebooks) = "
                f"{2**bits_per_codebook}, got {codebook_size}."
            )
        self.entropy_loss = entropy_loss
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.num_codebooks = num_codebooks
        self.default_temp = default_temp
        self.entropy_loss_weight = entropy_loss_weight
        self.commitment_loss_weight = commitment_loss_weight
        self.entropy_sample_size = entropy_sample_size
        self.dtype = kwargs.get("dtype", torch.float32)
        self.dim = dim

        embedding_dim = embedding_dim or codebook_dim
        has_projections = embedding_dim != codebook_dim
        self.project_in = (
            nn.Linear(embedding_dim, codebook_dim) if has_projections else nn.Identity()
        )
        self.project_out = (
            nn.Linear(codebook_dim, embedding_dim) if has_projections else nn.Identity()
        )

        if entropy_loss:
            self.register_buffer(
                "mask", 2 ** torch.arange(codebook_dim - 1, -1, -1, dtype=torch.int64)
            )

            all_codes = torch.arange(codebook_size, dtype=torch.int64)
            bits = ((all_codes[..., None] & self.mask) != 0).float()
            self.register_buffer("codebook", 2 * bits - 1.0)

    @jaxtyped_compile_safe(beartype)
    def forward(
        self,
        z: Float[torch.Tensor, "batch channels *spatial"],
        temp: Optional[float] = None,
    ) -> tuple[
        Float[torch.Tensor, "batch channels *spatial"],
        Float[torch.Tensor, "batch ..."],
        Int[torch.Tensor, "batch ..."],
    ]:
        """Quantize ``z`` of shape ``(B, C, *spatial)``.

        Indices have shape ``(B, *spatial)``, or ``(B, *spatial, num_codebooks)``
        if ``num_codebooks > 1``; the loss has shape ``(B, 1, ..., 1)``.
        """
        temp = temp or self.default_temp
        spatial_ndim = z.ndim - 2

        z = rearrange(z, "b d ... -> b ... d")
        z, ps = pack([z], "b * d")
        z = self.project_in(z)
        z = rearrange(z, "b n (c d) -> b n c d", c=self.num_codebooks)

        original_input = z
        z_q = torch.where(z > 0, 1.0, -1.0)
        z_q = z + (z_q - z).detach()

        commit_loss = (original_input - z_q.detach()).square().mean(dim=[1, 2, 3])
        loss = self.commitment_loss_weight * commit_loss

        z_q = rearrange(z_q, "b n c d -> b n (c d)")
        z_q = self.project_out(z_q)
        z_q = unpack(z_q, ps, "b * d")[0]
        z_q = rearrange(z_q, "b ... d -> b d ...")

        bit_values = 2 ** torch.arange(
            z.shape[-1] - 1, -1, -1, device=z.device, dtype=torch.int64
        )
        indices = reduce(
            (original_input > 0).long() * bit_values, "b n c d -> b n c", "sum"
        )
        indices = unpack(indices, ps, "b * c")[0]
        if self.num_codebooks == 1:
            indices = rearrange(indices, "... 1 -> ...")

        if self.entropy_loss:
            # Soft code assignments; subsample to bound the O(N x 2^d) cost.
            flat_input = rearrange(original_input, "b n c d -> (b n) c d")
            sampled = flat_input.shape[0] > self.entropy_sample_size
            if sampled:
                sample_idx = torch.randperm(
                    flat_input.shape[0], device=flat_input.device
                )[: self.entropy_sample_size]
                inputs = flat_input[sample_idx]
            else:
                inputs = original_input
            logits = 2 * torch.einsum(
                "... d, j d -> ... j", inputs, self.codebook.to(inputs.dtype)
            )
            prob = (logits / temp).softmax(dim=-1)
            if sampled:
                per_sample_entropy = entropy(prob).mean()
                avg_prob = prob.mean(dim=0)
            else:
                per_sample_entropy = entropy(prob).mean(dim=[1, 2])
                avg_prob = reduce(prob, "... c d -> c d", "mean")
            codebook_entropy = entropy(avg_prob).mean()
            loss = loss + self.entropy_loss_weight * (
                per_sample_entropy - codebook_entropy
            )

        loss = loss.reshape(-1, *([1] * (spatial_ndim + 1)))
        return z_q.to(self.dtype), loss, indices.to(torch.int32)

    def get_codebook_size(self) -> int:
        """Number of codes per codebook (``2 ** (codebook_dim // num_codebooks)``)."""
        return self.codebook_size

    def indices_to_codes(
        self, indices: Int[torch.Tensor, "..."]
    ) -> Float[torch.Tensor, "..."]:
        """Inverse of the index computation in :meth:`forward`; returns
        channels-first codes ``(B, C, *spatial)``."""
        bits = self.codebook_dim // self.num_codebooks
        bit_values = 2 ** torch.arange(
            bits - 1, -1, -1, device=indices.device, dtype=torch.int64
        )
        codes = 2 * ((indices.unsqueeze(-1).long() & bit_values) != 0).float() - 1.0
        if self.num_codebooks > 1:
            codes = codes.flatten(
                -2
            )  # (..., num_codebooks, bits) -> (..., codebook_dim)
        codes = self.project_out(codes).to(self.dtype)
        return codes.movedim(-1, 1)
