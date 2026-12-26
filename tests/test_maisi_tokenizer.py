"""Tests for :class:`MAISITokenizer`.

The published NVIDIA MAISI weights are distributed under a separate license and
are not available in CI, so these tests exercise the architecture with a small,
randomly-initialised config. They verify instantiation, the encode/decode shape
round-trip on a tiny 3D volume (CPU only), and ``from_pretrained`` error
handling for a missing path. Anything that genuinely needs the real pretrained
weights is gated behind the network marker / skip.
"""

import pytest
import torch

from medtokenizers.networks import MAISITokenizer
from medtokenizers.networks.continuous import NetworkEval
from medtokenizers.networks.nvidia_maisi import convert_nvidia_weights


@pytest.fixture
def small_config() -> dict:
    """A tiny, random-init override of ``MAISITokenizer.DEFAULT_CONFIG``.

    Keeps the MAISI architecture (3D VAE, separate quant convs, etc.) while
    shrinking channels/resolution so the model is cheap to build and run on CPU.
    """
    return {
        "channels": 8,
        "channels_mult": (1, 2),
        "num_res_blocks": 1,
        "z_channels": 4,
        "latent_channels": 4,
        "resolution": 32,
        "spatial_compression": 4,
        "decoder_blocks_per_stage": [1, 1, 0],
    }


def test_maisi_instantiation(small_config: dict) -> None:
    """A small MAISI tokenizer builds with MAISI defaults applied."""
    model = MAISITokenizer(**small_config)

    assert model.dim == 3
    assert model.formulation == "VAE"
    # MAISI uses separate mu/log-sigma quant convs.
    assert model.separate_quant_conv is True
    assert model.num_parameters() > 0


def test_maisi_default_config_values() -> None:
    """The MAISI-specific architecture defaults are preserved."""
    config = MAISITokenizer.DEFAULT_CONFIG

    assert config["dim"] == 3
    assert config["formulation"] == "VAE"
    assert config["use_encoder_mid"] is False
    assert config["decoder_blocks_per_stage"] == [2, 2, 0]


def test_maisi_encode_decode_round_trip(small_config: dict) -> None:
    """encode() then decode() returns the original spatial shape."""
    model = MAISITokenizer(**small_config).to(torch.float32)
    model.eval()

    x = torch.randn(1, 1, 32, 32, 32, dtype=torch.float32)

    with torch.no_grad():
        latent, distribution_output = model.encode(x)
        recon = model.decode(latent)

    # 4x spatial compression on a 32^3 volume -> 8^3 latent grid.
    assert latent.shape == (1, model.latent_channels, 8, 8, 8)
    assert recon.shape == x.shape
    # VAE encode returns (per-sample kl_loss, (mean, logvar)); eval uses the mean.
    kl_loss, (mean, logvar) = distribution_output
    assert kl_loss.shape == (1,)
    torch.testing.assert_close(latent, mean)
    assert logvar.shape == latent.shape


def test_maisi_forward_eval_returns_namedtuple(small_config: dict) -> None:
    """Eval-mode forward returns a NetworkEval namedtuple with matching shapes."""
    model = MAISITokenizer(**small_config).to(torch.float32)
    model.eval()

    x = torch.randn(1, 1, 32, 32, 32, dtype=torch.float32)

    with torch.no_grad():
        output = model(x)

    assert isinstance(output, NetworkEval)
    assert output.reconstructions.shape == x.shape
    assert output.latent.shape == (1, model.latent_channels, 8, 8, 8)
    # VAE posteriors are (mean, logvar).
    assert output.posteriors[0].shape == output.latent.shape


def test_maisi_forward_train_returns_dict(small_config: dict) -> None:
    """Training-mode forward returns a dict with reconstructions + kl_loss."""
    model = MAISITokenizer(**small_config).to(torch.float32)
    model.train()

    x = torch.randn(1, 1, 32, 32, 32, dtype=torch.float32)
    output = model(x)

    assert isinstance(output, dict)
    assert output["reconstructions"].shape == x.shape
    assert "kl_loss" in output
    assert "latent" in output


def test_maisi_from_pretrained_missing_path_raises() -> None:
    """from_pretrained on a non-existent path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        MAISITokenizer.from_pretrained("/nonexistent/maisi/checkpoint/path")


def test_maisi_pretrained_missing_path_raises(small_config: dict) -> None:
    """Constructing with a missing ``pretrained`` path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        MAISITokenizer(pretrained="/nonexistent/maisi/checkpoint/path", **small_config)


def test_maisi_get_training_config() -> None:
    """get_training_config exposes the documented MAISI hyperparameters."""
    config = MAISITokenizer.get_training_config()

    assert config["reconstruction_loss"] == "l1"
    assert config["kl_weight"] == pytest.approx(1e-7)
    assert config["perceptual_weight"] == pytest.approx(0.3)


@pytest.mark.skip(
    reason="Requires NVIDIA MAISI weights (NSCLv1 license), unavailable in CI. "
    "Convert with scripts/convert_maisi_to_hf.py and load locally to enable."
)
def test_maisi_load_real_pretrained_weights() -> None:  # pragma: no cover
    """Documents loading real converted MAISI weights (skipped in CI)."""
    model = MAISITokenizer.from_pretrained("weights/maisi_converted")
    assert model.formulation == "VAE"


@pytest.mark.parametrize("seed", [0, 1])
def test_converted_weights_reproduce_monai(seed: int) -> None:
    """With the same (random) weights, encoder and decoder match NVIDIA's network."""
    module = pytest.importorskip(
        "monai.apps.generation.maisi.networks.autoencoderkl_maisi", exc_type=Exception
    )
    torch.manual_seed(seed)
    reference = module.AutoencoderKlMaisi(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        latent_channels=4,
        num_channels=[32, 64, 128],
        num_res_blocks=[2, 2, 2],
        norm_num_groups=32,
        norm_eps=1e-6,
        attention_levels=[False] * 3,
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
        use_checkpointing=False,
        use_convtranspose=False,
        norm_float16=False,
        num_splits=1,
        dim_split=1,
    ).eval()
    model = MAISITokenizer(channels=32, resolution=32).eval()
    converted = convert_nvidia_weights(reference.state_dict())
    assert set(converted) == set(model.state_dict())
    model.load_state_dict(converted)

    x = torch.rand(1, 1, 16, 24, 20)
    with torch.no_grad():
        latent = reference.encode(x)[0]
        torch.testing.assert_close(model.encode(x)[0], latent, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            model.decode(latent), reference.decode(latent), atol=1e-4, rtol=1e-4
        )
