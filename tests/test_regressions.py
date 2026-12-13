"""Regression tests for specific bugs; each failed before its fix."""

import math

import pytest
import torch

from medtokenizers import (
    ContinuousTokenizer,
    DiscreteTokenizer,
    FSQuantizer,
    LFQuantizer,
    MAISITokenizer,
    VectorQuantizer,
)
from medtokenizers.modules.patch import SpatialCompressor, SpatialDecompressor

SMALL = {
    "channels": 8,
    "channels_mult": (1, 2),
    "num_res_blocks": 1,
    "resolution": 16,
    "spatial_compression": 2,
    "decoder_blocks_per_stage": [1, 1],
}


def test_fsq_tokenizer_default_levels_survive_save_load(tmp_path):
    # config recorded levels=[8, 8, 8] while FSQ was built with [8, 5, 5, 5].
    model = DiscreteTokenizer(dim=2, quantizer="FSQ", **SMALL)
    model.save_pretrained(tmp_path)
    loaded = DiscreteTokenizer.from_pretrained(str(tmp_path), map_location="cpu")
    assert loaded.quantizer.get_codebook_size() == 8 * 5 * 5 * 5


def test_vq_ema_update_is_running_mean_and_leaves_unused_codes():
    vq = VectorQuantizer(num_embeddings=2, embedding_dim=4, dim=1, use_ema=True)
    with torch.no_grad():
        vq.embedding.weight[0] = 0.1
        vq.embedding.weight[1] = 10.0
    z = torch.randn(4, 4, 8) * 0.01  # every vector is nearest to code 0
    vq.train()
    vq(z)
    expected_mean = z.permute(0, 2, 1).reshape(-1, 4).mean(0)
    torch.testing.assert_close(vq.embedding.weight[0], expected_mean)
    torch.testing.assert_close(vq.embedding.weight[1], torch.full((4,), 10.0))


def test_vq_dead_code_reset_with_more_dead_codes_than_vectors():
    vq = VectorQuantizer(
        num_embeddings=64,
        embedding_dim=4,
        dim=1,
        use_ema=True,
        reset_unused_codes=True,
        dead_code_threshold=0,
    ).train()
    z = torch.randn(1, 4, 4)  # 4 vectors, ~60 dead codes
    vq(z)
    vq(z)
    assert torch.isfinite(vq.embedding.weight).all()


def test_vq_reset_unused_codes_requires_ema():
    with pytest.raises(ValueError, match="use_ema"):
        VectorQuantizer(
            num_embeddings=8, embedding_dim=4, dim=2, reset_unused_codes=True
        )


def test_vq_use_norm_indices_to_codes_matches_forward():
    vq = VectorQuantizer(num_embeddings=8, embedding_dim=4, dim=2, use_norm=True).eval()
    with torch.no_grad():
        vq.embedding.weight.mul_(100)
    codes, _, indices = vq(torch.randn(1, 4, 3, 3))
    torch.testing.assert_close(vq.indices_to_codes(indices).movedim(-1, 1), codes)


def test_voronoi_without_jitter_equals_rearrange_and_inverts():
    x = torch.randn(1, 2, 8, 8)
    comp = SpatialCompressor(2, "voronoi", 2, resolution=8)
    decomp = SpatialDecompressor(2, "voronoi", 2, resolution=8, out_channels=2)
    torch.testing.assert_close(comp(x), SpatialCompressor(2, "rearrange", 2)(x))
    torch.testing.assert_close(decomp(comp(x)), x)


def test_voronoi_patching_through_tokenizer():
    # Encoder never forwarded `resolution`, so voronoi always raised.
    model = DiscreteTokenizer(
        dim=2, quantizer="FSQ", patch_size=2, patch_method="voronoi", **SMALL
    )
    assert model(torch.randn(1, 1, 16, 16))["reconstructions"].shape == (1, 1, 16, 16)


@pytest.mark.parametrize("quantizer", ["VQ", "FSQ"])
def test_detokenize_when_embedding_dim_equals_latent_size(quantizer):
    # Channels-last codes were mistaken for channels-first when C == H'.
    model = DiscreteTokenizer(
        dim=2, quantizer=quantizer, embedding_dim=8, num_embeddings=16, **SMALL
    ).eval()
    with torch.no_grad():
        indices, codes, _ = model.encode(torch.randn(1, 1, 16, 16))
        assert codes.shape[1:] == (8, 8, 8)
        torch.testing.assert_close(model.detokenize(indices), model.decode(codes))


def test_resfsq_get_latent_shape_includes_stage_axis():
    model = DiscreteTokenizer(dim=2, quantizer="RESFSQ", num_codebooks=3, **SMALL)
    x = torch.randn(2, 1, 16, 16)
    assert model.get_latent_shape(tuple(x.shape)) == tuple(model.tokenize(x).shape)


def test_tokenizers_reject_unknown_kwargs():
    with pytest.raises(TypeError, match="num_quantizers"):
        DiscreteTokenizer(dim=2, quantizer="RESFSQ", num_quantizers=3, **SMALL)
    with pytest.raises(TypeError, match="default_temp"):
        DiscreteTokenizer(dim=2, quantizer="LFQ", default_temp=0.1, **SMALL)


def test_continuous_vae_kl_is_per_sample():
    model = ContinuousTokenizer(dim=2, **SMALL).train()
    out = model(torch.randn(3, 1, 16, 16))
    assert out["kl_loss"].shape == (3,)


def test_separate_quant_conv_outputs_log_variance_like_monai():
    # MONAI's quant_conv_log_sigma predicts log-variance; it was used as log-std.
    model = ContinuousTokenizer(dim=2, **SMALL)
    with torch.no_grad():
        model.quant_conv_log_sigma.weight.zero_()
        model.quant_conv_log_sigma.bias.fill_(math.log(4.0))  # variance 4, std 2
    x = torch.randn(8, 1, 16, 16)
    model.train()
    z, (_, (mean, logvar)) = model.encode(x)
    assert (z - mean).std().item() == pytest.approx(2.0, rel=0.1)
    torch.testing.assert_close(logvar, torch.full_like(logvar, math.log(4.0)))
    model.eval()
    z_eval, (_, (mean_eval, _)) = model.encode(x)
    torch.testing.assert_close(z_eval, mean_eval)


def test_default_decoder_blocks_for_four_levels():
    # Default [2, 2, 0] raised IndexError for more than three levels.
    model = ContinuousTokenizer(
        dim=2,
        channels=8,
        channels_mult=(1, 1, 2, 2),
        resolution=16,
        spatial_compression=8,
    )
    assert model(torch.randn(1, 1, 16, 16))["reconstructions"].shape == (1, 1, 16, 16)


def test_maisi_save_pretrained_round_trip(tmp_path):
    model = MAISITokenizer(dim=2, **SMALL)
    model.save_pretrained(tmp_path)
    loaded = MAISITokenizer.from_pretrained(str(tmp_path))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)


def test_reconstruct_restores_training_mode():
    model = ContinuousTokenizer(dim=2, **SMALL).train()
    model.reconstruct(torch.randn(1, 1, 16, 16), roi_size=8)
    assert model.training
    model.encode_batch(torch.randn(2, 1, 16, 16), batch_size=1)
    assert model.training


def test_discrete_reconstruct_accepts_sw_batch_size():
    model = DiscreteTokenizer(dim=2, quantizer="FSQ", **SMALL)
    out = model.reconstruct(torch.randn(1, 1, 16, 16), roi_size=8, sw_batch_size=2)
    assert out.shape == (1, 1, 16, 16)


def test_fsq_rejects_unsupported_multi_codebook():
    with pytest.raises(ValueError):
        FSQuantizer(levels=[4, 4], num_codebooks=2, embedding_dim=4)


def test_lfq_rejects_inconsistent_codebook_size():
    with pytest.raises(ValueError, match="codebook_size"):
        LFQuantizer(codebook_size=16, codebook_dim=3, dim=2, entropy_loss=True)


# --- training ---------------------------------------------------------------


def _trainer(model, loss_fn=None, **kwargs):
    accelerate = pytest.importorskip("accelerate")
    from medtokenizers.training.trainer import Trainer

    accelerator = accelerate.Accelerator(cpu=True, **kwargs.pop("accel_kwargs", {}))
    return Trainer(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        accelerator=accelerator,
        loss_fn=loss_fn,
        callbacks=[],
        **kwargs,
    )


def _loader(n=4, size=16):
    return torch.utils.data.DataLoader(torch.rand(n, 1, size, size), batch_size=2)


def test_adversarial_losses_handle_inputs_below_receptive_field():
    # MultiScale returns [] for inputs smaller than its receptive field, and the
    # losses divided by len([]) / stacked an empty list.
    from medtokenizers.training.losses import VQGANLoss
    from medtokenizers.training.losses.adversarial import Adversarial, LeCAM

    for loss_type in ("hinge", "non_saturating", "vanilla"):
        adv = Adversarial(loss_type)
        assert adv.discriminator_loss([], []).item() == 0.0
        assert adv.generator_loss([]).item() == 0.0
    assert LeCAM()([], []).item() == 0.0

    loss = VQGANLoss(dim=2, perceptual_weight=0.0, discriminator_start_iter=0)
    tiny = torch.rand(1, 1, 4, 4)
    disc_loss, _ = loss.discriminator_step(tiny, tiny)
    gen_loss, _ = loss.generator_step(tiny, tiny + 0.1)
    assert disc_loss.item() == 0.0 and math.isfinite(gen_loss.item())


def test_adversarial_hinge_value():
    from medtokenizers.training.losses.adversarial import Adversarial

    real = [torch.tensor([0.5, 2.0]), torch.tensor([-1.0])]
    fake = [torch.tensor([0.0]), torch.tensor([-2.0, 1.0])]
    # mean over scales of per-scale means: real (0.25, 2.0), fake (1.0, 1.0)
    d = Adversarial("hinge").discriminator_loss(real, fake)
    assert d.item() == pytest.approx((0.25 + 2.0) / 2 + (1.0 + 1.0) / 2)
    g = Adversarial("hinge").generator_loss(fake)
    assert g.item() == pytest.approx(-(0.0 + -0.5) / 2)


def test_set_step_drives_discriminator_start():
    # iteration counted every generator_step call, including validation.
    from medtokenizers.training.losses import VQGANLoss

    loss = VQGANLoss(dim=2, perceptual_weight=0.0, discriminator_start_iter=3)
    x = torch.rand(1, 1, 32, 32)
    loss.set_step(0)
    for _ in range(5):
        _, d = loss.generator_step(x, x)
    assert loss.iteration == 0 and "adversarial_loss" not in d
    loss.set_step(3)
    _, d = loss.generator_step(x, x)
    assert "adversarial_loss" in d


def test_trainer_rejects_accelerator_gradient_accumulation():
    # Trainer divides the loss by its own accumulation steps; an Accelerator
    # configured with accumulation divided it a second time in backward().
    model = DiscreteTokenizer(dim=2, quantizer="FSQ", **SMALL)
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        _trainer(model, accel_kwargs={"gradient_accumulation_steps": 2})


def test_trainer_default_keeps_loss_weights():
    # The default LossConfig() zeroed CombinedPerceptual's gram/vgg weights.
    from medtokenizers.training.losses import CombinedPerceptual

    model = DiscreteTokenizer(dim=2, quantizer="FSQ", **SMALL)
    # SSIM mode avoids building VGG16, which needs downloaded weights.
    loss = CombinedPerceptual(dim=2, gram_weight=0.5, use_ssim_instead_of_lpips=True)
    trainer = _trainer(model, loss_fn=loss)
    trainer.fit(_loader(), epochs=1, steps_per_epoch=1)
    assert loss.gram_weight == 0.5


def test_trainer_callbacks_empty_list_is_respected():
    model = DiscreteTokenizer(dim=2, quantizer="FSQ", **SMALL)
    assert _trainer(model).callbacks == []


def test_resume_restores_model_and_discriminator(tmp_path):
    # load_checkpoint ran before accelerator.prepare(), so load_state restored
    # nothing; the discriminator was never saved.
    from medtokenizers.training.losses import VQGANLoss

    def make():
        torch.manual_seed(len(make.calls))
        make.calls.append(1)
        model = DiscreteTokenizer(dim=2, quantizer="FSQ", **SMALL)
        loss = VQGANLoss(dim=2, perceptual_weight=0.0, discriminator_start_iter=0)
        disc_opt = torch.optim.SGD(loss.discriminator.parameters(), lr=0.1)
        return _trainer(model, loss_fn=loss, disc_optimizer=disc_opt)

    make.calls = []
    a = make()
    a.fit(_loader(), epochs=1)
    a.save_checkpoint(str(tmp_path / "ckpt"))

    b = make()
    b.fit(_loader(), epochs=1, resume=str(tmp_path / "ckpt"))  # no epochs left
    for (name, pa), pb in zip(
        a.model.state_dict().items(), b.model.state_dict().values()
    ):
        assert torch.equal(pa, pb), name
    for pa, pb in zip(
        a.loss_fn.discriminator.parameters(), b.loss_fn.discriminator.parameters()
    ):
        assert torch.equal(pa, pb)
    assert b.global_step == a.global_step and b.loss_fn.iteration == a.global_step


def test_load_checkpoint_before_prepare_raises(tmp_path):
    model = DiscreteTokenizer(dim=2, quantizer="FSQ", **SMALL)
    (tmp_path / "ckpt").mkdir()
    with pytest.raises(ValueError, match="prepare"):
        _trainer(model).load_checkpoint(str(tmp_path / "ckpt"))


class _FakeTrainer:
    """Writes the directory layout Trainer.save_checkpoint produces."""

    accelerator = None

    def save_checkpoint(self, path, metadata):
        import json
        from pathlib import Path

        Path(path).mkdir(parents=True)
        (Path(path) / "metadata.json").write_text(json.dumps(metadata))

    def _log(self, msg):
        pass


def test_checkpoint_periodic_save_without_monitored_metric(tmp_path):
    # on_epoch_end returned early when the monitored key was missing, which
    # also skipped the periodic save.
    from medtokenizers.training.callbacks import Checkpoint

    cb = Checkpoint(str(tmp_path / "ckpt"), monitor="val_x", save_every_n_epochs=1)
    cb.on_epoch_end(_FakeTrainer(), 0, {"train_loss": 1.0})
    assert (tmp_path / "ckpt_epoch0").is_dir()


def test_checkpoint_keep_last_n_keeps_best_and_seed_best(tmp_path):
    from medtokenizers.training.callbacks import Checkpoint

    cb = Checkpoint(
        str(tmp_path / "ckpt"), monitor="val", save_best_only=False, keep_last_n=2
    )
    for epoch, value in enumerate([0.1, 0.5, 0.4, 0.3]):
        cb.on_epoch_end(_FakeTrainer(), epoch, {"val": value})
    kept = sorted(p.name for p in tmp_path.iterdir())
    assert kept == ["ckpt_epoch0", "ckpt_epoch2", "ckpt_epoch3"]

    resumed = Checkpoint(str(tmp_path / "other"), monitor="val")
    resumed.seed_best(0.1)
    resumed.on_epoch_end(_FakeTrainer(), 4, {"val": 0.2})
    assert not (tmp_path / "other_epoch4").exists()


def test_lr_scheduler_callback_uses_monitor():
    from medtokenizers.training.callbacks import LRScheduler

    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=0)
    cb = LRScheduler(sched, monitor="val_total")
    for _ in range(3):
        cb.on_epoch_end(None, 0, {"val_total": 1.0})
    assert opt.param_groups[0]["lr"] < 1.0


# --- evaluation / inference / preprocessing ---------------------------------


def test_masked_metrics_average_over_mask_only():
    # Masking multiplied both inputs by the mask, then averaged over all voxels.
    from medtokenizers.evaluation.metrics import compute_mae, compute_mse, compute_ssim

    target = torch.zeros(1, 1, 16, 16)
    recon = torch.zeros(1, 1, 16, 16)
    recon[..., :4, :] = 0.5
    mask = torch.zeros(1, 1, 16, 16)
    mask[..., :4, :] = 1
    assert compute_mse(recon, target, mask) == pytest.approx(0.25)
    assert compute_mae(recon, target, mask) == pytest.approx(0.5)
    assert compute_mse(recon, target, 1 - mask) == 0.0
    assert compute_ssim(recon, target, mask=1 - mask) > compute_ssim(
        recon, target, mask=mask
    )


def test_evaluator_unpacks_dict_batch():
    # `batch.get("image") or ...` called bool() on a multi-element tensor.
    from medtokenizers.evaluation.evaluator import TokenizerEvaluator

    images = torch.rand(2, 1, 4, 4)
    got, mask = TokenizerEvaluator._unpack_batch(None, {"image": images})
    assert got is images and mask is None


def test_evaluator_residual_fsq_codebook_size():
    from medtokenizers.evaluation.evaluator import TokenizerEvaluator

    model = DiscreteTokenizer(dim=2, quantizer="RESFSQ", num_codebooks=2, **SMALL)
    evaluator = TokenizerEvaluator(model, device="cpu")
    assert evaluator.codebook_size == model.quantizer.layers[0].codebook_size


def test_save_indices_keeps_dotted_names(tmp_path):
    from medtokenizers.inference import load_latents, save_indices, save_latents

    save_indices(torch.zeros(1, 2, 2, dtype=torch.long), tmp_path / "sub-01_ses.1")
    save_indices(torch.ones(1, 2, 2, dtype=torch.long), tmp_path / "sub-01_ses.2")
    save_latents(torch.zeros(1, 2), tmp_path / "lat.v1")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "lat.v1.npz",
        "sub-01_ses.1.npz",
        "sub-01_ses.2.npz",
    ]
    assert load_latents(tmp_path / "lat.v1.npz").shape == (1, 2)


def test_resample_to_spacing_rounds_target_size():
    # (10 * 0.3 / 0.1) == 29.999..., which astype(int) floored to 29.
    from medtokenizers.preprocessing import resample_to_spacing

    x = torch.rand(1, 1, 10, 10, 10)
    out = resample_to_spacing(x, (0.3, 0.3, 0.3), (0.1, 0.1, 0.1))
    assert out.shape[2:] == (30, 30, 30)
    assert resample_to_spacing(x, (1.0, 1.0, 1.0)) is x


def test_nifti_round_trip(tmp_path):
    pytest.importorskip("medrs")
    import numpy as np

    from medtokenizers.preprocessing import load_nifti, save_nifti

    volume = np.random.rand(4, 5, 6).astype(np.float32)
    save_nifti(volume, tmp_path / "a.nii.gz", spacing=(1.0, 2.0, 3.0))
    loaded, meta = load_nifti(tmp_path / "a.nii.gz")
    np.testing.assert_allclose(loaded, volume)
    assert tuple(meta["spacing"]) == (1.0, 2.0, 3.0)

    save_nifti(volume, tmp_path / "b.nii.gz", reference_path=tmp_path / "a.nii.gz")
    assert tuple(load_nifti(tmp_path / "b.nii.gz")[1]["spacing"]) == (1.0, 2.0, 3.0)


@pytest.mark.parametrize(
    ("value", "expected"), [("1", True), ("yes", True), ("0", False), ("False", False)]
)
def test_config_env_bools(monkeypatch, value, expected):
    from medtokenizers.config import Config

    monkeypatch.setenv("ALLOW_TF32", value)
    assert Config.from_env().allow_tf32 is expected


def test_load_tokenizer_moves_model_to_device(tmp_path):
    # Weights were loaded into the CPU-initialised model and it never moved.
    # "meta" stands in for a GPU so this runs on CPU-only machines.
    from medtokenizers.inference import load_tokenizer

    ContinuousTokenizer(dim=2, **SMALL).save_pretrained(str(tmp_path))
    model = load_tokenizer(str(tmp_path), device="meta")
    assert next(model.parameters()).device.type == "meta"
