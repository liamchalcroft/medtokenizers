"""Small shared helpers: compile-safe type checking, STE rounding, entropy, norms."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from jaxtyping import Float

F_co = TypeVar("F_co", bound=Callable)


def _is_compiling() -> bool:
    """Check if we're inside torch.compile/dynamo tracing."""
    try:
        return torch.compiler.is_compiling()
    except AttributeError:
        # Fallback for older PyTorch versions
        try:
            return torch._dynamo.is_compiling()  # type: ignore[attr-defined]
        except AttributeError:
            return False


def jaxtyped_compile_safe(typechecker: Callable) -> Callable[[F_co], F_co]:
    """Jaxtyping decorator that skips type checking during torch.compile.

    When torch.dynamo traces a function for compilation, beartype's runtime
    type checking can fail because dynamo uses proxy objects that don't
    satisfy the type annotations (even though the actual tensors do).

    This wrapper detects compilation context and bypasses type checking,
    while still applying it during normal eager execution.

    Usage:
        from medtokenizers.modules.utils import jaxtyped_compile_safe
        from beartype import beartype

        @jaxtyped_compile_safe(beartype)
        def forward(self, x: Float[torch.Tensor, "batch channels *spatial"]) -> ...:
            ...
    """
    from jaxtyping import jaxtyped

    def decorator(fn: F_co) -> F_co:
        # Apply jaxtyped with beartype for eager mode
        typed_fn = jaxtyped(typechecker=typechecker)(fn)

        @wraps(fn)
        def wrapper(*args, **kwargs):
            if _is_compiling():
                # Skip type checking during compilation
                return fn(*args, **kwargs)
            return typed_fn(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


class _RoundSTE(torch.autograd.Function):
    """Round in the forward pass; identity gradient (clamped to +-1e4) backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.round()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.clamp(-1e4, 1e4)


def round_ste(z: Float[torch.Tensor, ...]) -> Float[torch.Tensor, ...]:
    """``round(z)`` with a straight-through (identity) gradient."""
    return _RoundSTE.apply(z)


def log(t: Float[torch.Tensor, ...], eps: float = 1e-5) -> Float[torch.Tensor, ...]:
    """``log(max(t, eps))``."""
    return t.clamp(min=eps).log()


def entropy(prob: Float[torch.Tensor, "... K"]) -> Float[torch.Tensor, ...]:
    """Shannon entropy (nats) over the last dimension."""
    return (-prob * log(prob)).sum(dim=-1)


def nonlinearity(x: Float[torch.Tensor, ...]) -> Float[torch.Tensor, ...]:
    """SiLU activation."""
    return F.silu(x)


def Normalize(in_channels: int, num_groups: int = 32) -> nn.GroupNorm:
    """GroupNorm(eps=1e-6) with the largest group count <= ``num_groups`` that
    divides ``in_channels``."""
    num_groups = min(num_groups, in_channels)
    while in_channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(
        num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True
    )


def validate_tensor_input(
    x: torch.Tensor,
    expected_dim: int,
    expected_channels: int,
    name: str = "encode",
) -> None:
    """Raise ``TypeError``/``ValueError`` unless ``x`` is a finite floating-point
    ``(B, expected_channels, *spatial)`` tensor with ``expected_dim`` spatial axes."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(
            f"{name}() expected torch.Tensor, got {type(x).__name__}. "
            "Convert your input to a tensor first."
        )

    # Check dtype is floating point
    if not x.is_floating_point():
        raise TypeError(
            f"{name}() expected floating point tensor, got {x.dtype}. "
            "Convert with x.float() or x.to(torch.float32)."
        )

    # Check number of dimensions
    expected_ndim = expected_dim + 2  # batch + channels + spatial
    if x.ndim != expected_ndim:
        raise ValueError(
            f"{name}() expected {expected_ndim}D tensor (batch, channels, *spatial), "
            f"got {x.ndim}D tensor with shape {tuple(x.shape)}. "
            f"For {expected_dim}D spatial, input should be "
            f"{'(B, C, H, W)' if expected_dim == 2 else '(B, C, H, W, D)'}."
        )

    # Check channel count
    actual_channels = x.shape[1]
    if actual_channels != expected_channels:
        raise ValueError(
            f"{name}() expected {expected_channels} input channels, "
            f"got {actual_channels}. Check your model's in_channels parameter."
        )

    # One reduction (and one host sync) for both checks.
    if not torch.isfinite(x).all():
        kind = "NaN" if torch.isnan(x).any() else "Inf"
        raise ValueError(
            f"{name}() received input containing {kind} values. "
            "Check your data preprocessing pipeline."
        )
