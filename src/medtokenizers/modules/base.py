"""Abstract base classes for quantizers and tokenizers.

``BaseTokenizer`` also provides Hugging Face Hub style save/load, mini-batched
encode/decode and sliding-window reconstruction.
"""

from __future__ import annotations

import itertools
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn
from beartype import beartype
from jaxtyping import Float, Int

from .utils import jaxtyped_compile_safe

if TYPE_CHECKING:
    from collections.abc import Generator

logger = logging.getLogger(__name__)


class BaseQuantizer(ABC, nn.Module):
    """Interface for quantizers.

    ``forward(z)`` returns ``(codes, loss, indices)``: codes with ``z``'s shape,
    an auxiliary loss, and integer indices. ``indices_to_codes`` inverts the
    index mapping. ``dtype`` is the output dtype of ``codes``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.dtype: torch.dtype = torch.float32

    @abstractmethod
    @jaxtyped_compile_safe(beartype)
    def forward(
        self, z: Float[torch.Tensor, "batch channels *spatial"]
    ) -> tuple[
        Float[torch.Tensor, "batch channels *spatial"],
        Float[torch.Tensor, "batch *loss_dims"],
        Int[torch.Tensor, "batch *spatial"],
    ]:
        pass

    @abstractmethod
    def indices_to_codes(
        self, indices: Int[torch.Tensor, "batch *spatial"]
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        pass

    def get_codebook_size(self) -> int:
        """Number of distinct codes an index can take."""
        raise NotImplementedError("Subclass must implement get_codebook_size()")


class BaseTokenizer(ABC, nn.Module):
    """Interface for tokenizers, plus persistence and batch/sliding-window helpers.

    Subclasses store their constructor arguments in ``self.config`` so that
    :meth:`save_pretrained` / :meth:`from_pretrained` can rebuild them.
    """

    config_name: str = "config.json"
    weights_name: str = "pytorch_model.bin"

    def __init__(self, dim: Optional[int] = None, name: str = "BaseTokenizer") -> None:
        super().__init__()
        if dim is not None:
            if dim not in [2, 3]:
                raise ValueError(f"dim must be 2 or 3, got {dim}")
            self.dim = dim
        self.name = name
        self.config: dict[str, Any] = {}

    @abstractmethod
    @jaxtyped_compile_safe(beartype)
    def encode(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> tuple[torch.Tensor, ...]:
        pass

    @abstractmethod
    @jaxtyped_compile_safe(beartype)
    def decode(
        self, z: Float[torch.Tensor, "batch channels *spatial"]
    ) -> Float[torch.Tensor, "batch channels *spatial"]:
        pass

    @abstractmethod
    @jaxtyped_compile_safe(beartype)
    def forward(
        self, x: Float[torch.Tensor, "batch channels *spatial"]
    ) -> dict[str, torch.Tensor]:
        pass

    @contextmanager
    def inference_mode(self) -> Generator[BaseTokenizer, None, None]:
        """Context manager: eval mode and ``torch.inference_mode``; the previous
        train/eval mode is restored on exit."""
        was_training = self.training
        try:
            self.eval()
            with torch.inference_mode():
                yield self
        finally:
            if was_training:
                self.train()

    def num_parameters(self) -> int:
        """Total number of parameters (trainable or not)."""
        return sum(p.numel() for p in self.parameters())

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """Encode to the stored representation (latents or indices)."""
        raise NotImplementedError("Subclasses must implement tokenize()")

    def detokenize(self, z: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`tokenize`."""
        return self.decode(z)

    def compile(
        self, mode: str = "reduce-overhead", fullgraph: bool = False, **kwargs
    ) -> "BaseTokenizer":
        """Return ``torch.compile(self, dynamic=False, ...)``.

        Unlike :meth:`torch.nn.Module.compile`, this does not compile in place:
        it returns a new compiled wrapper and leaves ``self`` unchanged.
        """
        return torch.compile(
            self, mode=mode, dynamic=False, fullgraph=fullgraph, **kwargs
        )

    def save_pretrained(
        self, save_directory: str | Path, push_to_hub: bool = False, **kwargs
    ) -> None:
        """Write ``config.json`` and ``pytorch_model.bin`` to ``save_directory``."""
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        config_path = save_directory / self.config_name
        with open(config_path, "w") as f:
            json.dump(self.config, f, indent=2)

        weights_path = save_directory / self.weights_name
        torch.save(self.state_dict(), weights_path)

        logger.info("Model saved to %s", save_directory)

        if push_to_hub:
            self.push_to_hub(str(save_directory), **kwargs)

    @classmethod
    def from_pretrained(
        cls, model_name_or_path: str, map_location: Optional[str] = None, **kwargs
    ) -> BaseTokenizer:
        """Load from a ``save_pretrained`` directory or a Hub repo id.

        ``kwargs`` override saved config entries. If ``map_location`` is given
        the model is moved there; otherwise it stays on CPU.
        """
        model_path = Path(model_name_or_path)

        # Check if local path exists
        if model_path.exists():
            config_path = model_path / cls.config_name
            weights_path = model_path / cls.weights_name
        else:
            # Try HuggingFace Hub
            try:
                from huggingface_hub import hf_hub_download

                config_path = Path(
                    hf_hub_download(
                        repo_id=model_name_or_path, filename=cls.config_name
                    )
                )
                weights_path = Path(
                    hf_hub_download(
                        repo_id=model_name_or_path, filename=cls.weights_name
                    )
                )
            except ImportError as err:
                raise ImportError(
                    "huggingface_hub is required to load from HuggingFace Hub. "
                    "Install it with: pip install huggingface_hub"
                ) from err
            except Exception as e:
                raise ValueError(
                    f"Could not find model at {model_name_or_path}. "
                    f"Ensure it exists locally or on HuggingFace Hub. Error: {e}"
                ) from e

        # Load config
        with open(config_path) as f:
            config = json.load(f)

        # Merge with kwargs (kwargs take precedence)
        config.update(kwargs)

        # Create model instance
        model = cls(**config)

        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        if map_location is not None:
            model.to(map_location)

        logger.info("Model loaded from %s", model_name_or_path)
        return model

    def push_to_hub(
        self,
        repo_id: str,
        save_directory: Optional[str] = None,
        commit_message: str = "Upload model",
        private: bool = False,
        **kwargs,
    ) -> None:
        """Upload to the Hub, saving to ``save_directory`` (default
        ``./<repo name>``) first if it holds no config."""
        try:
            from huggingface_hub import HfApi
        except ImportError as err:
            raise ImportError(
                "huggingface_hub is required for Hub upload. "
                "Install it with: pip install huggingface_hub"
            ) from err

        # Save to temp directory if not provided
        save_path: Path
        if save_directory is None:
            save_path = Path(f"./{repo_id.split('/')[-1]}")
        else:
            save_path = Path(save_directory)

        # Save if not already saved
        if not (save_path / self.config_name).exists():
            self.save_pretrained(save_path)

        # Upload
        api = HfApi()
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(save_path),
            repo_id=repo_id,
            commit_message=commit_message,
            **kwargs,
        )

        logger.info("Model uploaded to https://huggingface.co/%s", repo_id)

    def load_encoder_decoder_weights(
        self,
        pretrained_path: str | Path,
        strict: bool = False,
        verbose: bool = True,
    ) -> tuple[list[str], list[str]]:
        """Transfer compatible weights from another tokenizer's checkpoint.

        Loads every key present in both state dicts with matching shapes, except
        ``quantizer.*`` and ``distribution.*``. Shape mismatches are skipped (and
        logged if ``verbose``), or raise for ``encoder.*``/``decoder.*`` keys when
        ``strict``. ``pretrained_path`` is a weights file or a
        ``save_pretrained`` directory; ``state_dict``/``model`` wrappers are
        unwrapped. Returns ``(loaded_keys, skipped_keys)``.
        """
        pretrained_path = Path(pretrained_path)

        if pretrained_path.is_dir():
            weights_file = pretrained_path / self.weights_name
            if not weights_file.exists():
                raise FileNotFoundError(
                    f"No '{self.weights_name}' found in {pretrained_path}."
                )
        else:
            weights_file = pretrained_path

        pretrained_state = torch.load(
            weights_file, map_location="cpu", weights_only=True
        )

        if "state_dict" in pretrained_state:
            pretrained_state = pretrained_state["state_dict"]
        elif "model" in pretrained_state:
            pretrained_state = pretrained_state["model"]
        elif "unet_state_dict" in pretrained_state:
            pretrained_state = pretrained_state["unet_state_dict"]

        model_state = self.state_dict()

        loaded_keys: list[str] = []
        skipped_keys: list[str] = []
        skip_prefixes = ("quantizer.", "distribution.")
        strict_prefixes = ("encoder.", "decoder.")

        for key, pretrained_tensor in pretrained_state.items():
            if key.startswith(skip_prefixes) or key not in model_state:
                skipped_keys.append(key)
                continue
            model_shape = model_state[key].shape
            if pretrained_tensor.shape != model_shape:
                if strict and key.startswith(strict_prefixes):
                    raise ValueError(
                        f"Shape mismatch for {key}: pretrained "
                        f"{tuple(pretrained_tensor.shape)} vs model {tuple(model_shape)}."
                    )
                skipped_keys.append(key)
                if verbose:
                    logger.info(
                        "Skipping %s: shape %s vs %s",
                        key,
                        tuple(pretrained_tensor.shape),
                        tuple(model_shape),
                    )
                continue
            model_state[key] = pretrained_tensor
            loaded_keys.append(key)

        self.load_state_dict(model_state)

        if verbose:
            logger.info(
                "Loaded %d keys from %s, skipped %d",
                len(loaded_keys),
                weights_file,
                len(skipped_keys),
            )

        return loaded_keys, skipped_keys

    @classmethod
    def from_pretrained_encoder_decoder(
        cls,
        pretrained_path: str | Path,
        strict: bool = False,
        verbose: bool = True,
        **kwargs,
    ) -> "BaseTokenizer":
        """``cls(**kwargs)`` followed by :meth:`load_encoder_decoder_weights`."""
        model = cls(**kwargs)
        model.load_encoder_decoder_weights(
            pretrained_path, strict=strict, verbose=verbose
        )
        return model

    def _map_batches(
        self, fn, x: torch.Tensor, batch_size: int, show_progress: bool, desc: str
    ) -> torch.Tensor:
        starts: Iterable[int] = range(0, x.shape[0], batch_size)
        if show_progress:
            from tqdm import tqdm

            starts = tqdm(starts, desc=desc)
        with self.inference_mode():
            return torch.cat([fn(x[i : i + batch_size]) for i in starts], dim=0)

    def encode_batch(
        self, x: torch.Tensor, batch_size: int = 8, show_progress: bool = False
    ) -> torch.Tensor:
        """:meth:`tokenize` ``x`` in mini-batches of ``batch_size`` (eval mode)."""
        return self._map_batches(
            self.tokenize, x, batch_size, show_progress, "Encoding"
        )

    def decode_batch(
        self, z: torch.Tensor, batch_size: int = 8, show_progress: bool = False
    ) -> torch.Tensor:
        """:meth:`detokenize` ``z`` in mini-batches of ``batch_size`` (eval mode)."""
        return self._map_batches(
            self.detokenize, z, batch_size, show_progress, "Decoding"
        )

    @torch.inference_mode()
    def reconstruct(
        self,
        x: torch.Tensor,
        roi_size: tuple[int, ...] | Optional[int] = None,
        overlap: float = 0.5,
        sw_batch_size: int = 1,
    ) -> torch.Tensor:
        """Eval-mode ``detokenize(tokenize(x))``, optionally over sliding windows.

        With ``roi_size`` set, ``x`` is zero-padded to a whole number of windows,
        windows with fractional ``overlap`` are reconstructed ``sw_batch_size`` at
        a time, blended with a Gaussian weight that favours window centres, and
        cropped back to ``x``'s shape. The model's train/eval mode is restored.
        """
        was_training = self.training
        self.eval()
        try:
            return self._reconstruct(x, roi_size, overlap, sw_batch_size)
        finally:
            self.train(was_training)

    def _reconstruct(
        self,
        x: torch.Tensor,
        roi_size: tuple[int, ...] | Optional[int],
        overlap: float,
        sw_batch_size: int,
    ) -> torch.Tensor:
        if roi_size is None:
            return self.detokenize(self.tokenize(x))

        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"reconstruct() expected torch.Tensor, got {type(x).__name__}."
            )
        if not x.is_floating_point():
            raise TypeError(
                f"reconstruct() expected floating point tensor, got {x.dtype}."
            )

        dim = getattr(self, "dim", None)
        if dim is None:
            if x.ndim == 4:
                dim = 2
            elif x.ndim == 5:
                dim = 3
            else:
                raise ValueError(
                    "reconstruct() expected input with 4D (B, C, H, W) or "
                    f"5D (B, C, H, W, D) shape, got {x.ndim}D."
                )
        else:
            expected_ndim = dim + 2
            if x.ndim != expected_ndim:
                raise ValueError(
                    f"reconstruct() expected {expected_ndim}D input for dim={dim}, "
                    f"got {x.ndim}D with shape {tuple(x.shape)}."
                )

        if not (0.0 <= overlap < 1.0):
            raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap}.")

        if isinstance(roi_size, int):
            if roi_size <= 0:
                raise ValueError(f"roi_size must be > 0, got {roi_size}.")
            roi_size = (roi_size,) * dim
        else:
            if not isinstance(roi_size, (tuple, list)):
                raise TypeError(
                    "roi_size must be an int or a tuple/list of ints, "
                    f"got {type(roi_size).__name__}."
                )
            roi_size = tuple(roi_size)
            if len(roi_size) != dim:
                raise ValueError(
                    f"roi_size must have length {dim} for dim={dim}, "
                    f"got {len(roi_size)}."
                )
            if any((not isinstance(size, int) or size <= 0) for size in roi_size):
                raise ValueError(
                    f"roi_size must contain positive ints, got {roi_size}."
                )

        device = next(self.parameters()).device

        def gaussian_1d(length: int) -> torch.Tensor:
            coords = torch.linspace(-1, 1, length)
            g = torch.exp(-(coords**2) / 0.5)
            return g / g.max()

        def calc_padding(dim_size: int, stride: int, win: int) -> int:
            if dim_size < win:
                return win - dim_size
            n_windows = (dim_size - win + stride - 1) // stride
            padded_size = n_windows * stride + win
            return max(0, padded_size - dim_size)

        # Sliding window inference (dim-generic over 2D / 3D spatial axes).
        batch = x.shape[0]
        orig_spatial = tuple(x.shape[2:])
        win = tuple(roi_size)

        # Compute stride from overlap for each spatial axis.
        strides = tuple(int(w * (1 - overlap)) for w in win)
        if any(s < 1 for s in strides):
            raise ValueError(
                "overlap is too high for roi_size; computed stride must be >= 1."
            )

        # Calculate padding for each spatial axis.
        pads = tuple(
            calc_padding(size, stride, w)
            for size, stride, w in zip(orig_spatial, strides, win)
        )

        # Pad input. nn.functional.pad expects pad sizes in reverse spatial order,
        # i.e. (last_dim_low, last_dim_high, ..., first_dim_low, first_dim_high).
        if any(p > 0 for p in pads):
            pad_arg: list[int] = []
            for p in reversed(pads):
                pad_arg.extend((0, p))
            x = nn.functional.pad(x, pad_arg, mode="constant", value=0)

        spatial = tuple(x.shape[2:])

        # Gaussian importance map as the outer product of 1D windows. Each 1D
        # window is reshaped to occupy its own spatial axis so the product
        # broadcasts to the full (win[0], ..., win[dim - 1]) shape.
        importance = torch.ones(win)
        for axis in range(dim):
            shape = [1] * dim
            shape[axis] = win[axis]
            importance = importance * gaussian_1d(win[axis]).reshape(shape)
        importance = importance.to(device)
        # Broadcast over leading batch and channel dimensions.
        weight = importance[(None, None) + (slice(None),) * dim]

        # Enumerate window start positions. Iteration order matches nested loops
        # with the first spatial axis varying slowest.
        position_ranges = [
            range(0, size - w + 1, stride)
            for size, w, stride in zip(spatial, win, strides)
        ]
        positions: list[tuple[int, ...]] = list(itertools.product(*position_ranges))

        assert len(positions) > 0, (
            "Sliding window produced no output - check roi_size and stride"
        )

        def window_slices(start: tuple[int, ...]) -> tuple[slice, ...]:
            spatial_slices = tuple(slice(s, s + w) for s, w in zip(start, win))
            return (slice(None), slice(None)) + spatial_slices

        first_slices = (slice(None), slice(None)) + tuple(slice(0, w) for w in win)
        first_window = x[first_slices].to(device)
        first_out = self.detokenize(self.tokenize(first_window))
        out_channels = first_out.shape[1]

        output = torch.zeros(batch, out_channels, *spatial, device=device)
        importance_map = torch.zeros(batch, 1, *spatial, device=device)

        first_dst = window_slices(positions[0])
        output[first_dst] += first_out * weight
        importance_map[first_dst] += weight

        remaining_positions = positions[1:]
        for batch_start in range(0, len(remaining_positions), sw_batch_size):
            batch_positions = remaining_positions[
                batch_start : batch_start + sw_batch_size
            ]

            windows = [x[window_slices(start)] for start in batch_positions]
            batch_windows = torch.cat(windows, dim=0).to(device)

            batch_out = self.detokenize(self.tokenize(batch_windows))

            for i, start in enumerate(batch_positions):
                window_out = batch_out[i * batch : (i + 1) * batch]
                dst = window_slices(start)
                output[dst] += window_out * weight
                importance_map[dst] += weight

        output = output / importance_map

        # Crop to original size.
        if any(p > 0 for p in pads):
            crop = (slice(None), slice(None)) + tuple(
                slice(0, size) for size in orig_spatial
            )
            output = output[crop]

        return output

    def get_latent_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Shape of :meth:`tokenize` output for an input of ``input_shape``."""
        raise NotImplementedError("Subclasses must implement get_latent_shape()")
