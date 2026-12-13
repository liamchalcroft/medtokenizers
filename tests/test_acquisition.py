"""Tests for physics-based acquisition simulation, using synthetic phantoms."""

import math

import pytest
import torch

from medtokenizers.acquisition import (
    AcquisitionParams,
    RandomAcquisition,
    rigid_pose,
    simulate_acquisition,
)


def _affine(spacing, origin=(0.0, 0.0, 0.0)):
    aff = torch.diag(torch.tensor([*spacing, 1.0], dtype=torch.float64))
    aff[:3, 3] = torch.tensor(origin, dtype=torch.float64)
    return aff


def _staircase(n=64):
    """One impulse per slice position, each in its own column: x[0, i, 0, i] = 1."""
    x = torch.zeros(1, n, 1, n)
    x[0, torch.arange(n), 0, torch.arange(n)] = 1.0
    return x


def _fwhm(p):
    half = p.max() / 2
    above = torch.nonzero(p >= half).flatten()
    lo, hi = above[0].item(), above[-1].item()
    left = lo - 1 + (half - p[lo - 1]) / (p[lo] - p[lo - 1])
    right = hi + (p[hi] - half) / (p[hi] - p[hi + 1])
    return (right - left).item()


def _crossing(p, level, edge):
    """Sub-voxel position where ``p`` crosses ``level``, nearest to ``edge``."""
    hits = [
        i + (level - p[i].item()) / (p[i + 1] - p[i]).item()
        for i in range(len(p) - 1)
        if (p[i] - level) * (p[i + 1] - level) <= 0 and p[i] != p[i + 1]
    ]
    return min(hits, key=lambda c: abs(c - edge))


def _blob(n=40, sigma_mm=3.0):
    aff = torch.tensor(
        [
            [0.0, -1.2, 0.0, 30.0],
            [1.0, 0.0, 0.0, -20.0],
            [0.0, 0.0, 0.9, 5.0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float64,
    )
    idx = torch.stack(
        torch.meshgrid(*(torch.arange(n, dtype=torch.float64),) * 3, indexing="ij"), -1
    )
    world = idx @ aff[:3, :3].T + aff[:3, 3]
    centre = (
        aff[:3, :3] @ torch.tensor([17.0, 22.0, 20.0], dtype=torch.float64) + aff[:3, 3]
    )
    img = torch.exp(-((world - centre) ** 2).sum(-1) / (2 * sigma_mm**2))[None].float()
    return img, aff, centre


def _world_centroid(img, aff):
    w = img[0].double()
    idx = torch.stack(
        torch.meshgrid(
            *(torch.arange(k, dtype=torch.float64) for k in w.shape), indexing="ij"
        ),
        -1,
    )
    ci = (idx * w[..., None]).sum((0, 1, 2)) / w.sum()
    return aff[:3, :3] @ ci + aff[:3, 3]


@pytest.mark.parametrize("grid", ["native", "input"])
def test_identity_params_leave_image_unchanged(grid):
    img, aff, _ = _blob(24)
    for params in (
        AcquisitionParams(),
        AcquisitionParams(
            slice_axis=1,
            slice_thickness_mm=1.2,
            slice_spacing_mm=1.2,
            coverage_mm=24 * 1.2,
            inplane_mm=0.9,
        ),
    ):
        out = simulate_acquisition(img, params, aff, output_grid=grid)
        torch.testing.assert_close(out.image, img, atol=1e-6, rtol=0)
        torch.testing.assert_close(out.affine, aff)


@pytest.mark.parametrize("profile,tol", [("box", 0.02), ("gaussian", 0.05)])
def test_slice_profile_fwhm(profile, tol):
    dx, t = 0.25, 3.0
    out = simulate_acquisition(
        _staircase(),
        AcquisitionParams(slice_axis=2, slice_thickness_mm=t, slice_profile=profile),
        _affine((dx,) * 3),
    )
    k = out.image.shape[-1] // 2
    p = out.image[0, :, 0, k]  # sensitivity of slice k to an impulse at each position
    assert abs(_fwhm(p) * dx - t) < tol * t
    assert p.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_impulses_in_gap_vanish():
    dx, t, s = 0.5, 1.0, 3.0
    aff, x = _affine((dx,) * 3), _staircase()
    # Half-voxel slab offset puts slice centres on voxel centres.
    params = AcquisitionParams(
        slice_axis=2,
        slice_thickness_mm=t,
        slice_spacing_mm=s,
        coverage_offset_mm=dx / 2,
    )
    native = simulate_acquisition(x, params, aff)
    full = simulate_acquisition(x, params, aff, output_grid="input")
    assert native.meta["gap_mm"] == pytest.approx(2.0)
    centres = native.affine[2, 3] / dx + torch.arange(native.image.shape[-1]) * (
        s / dx
    )  # input indices
    dist_mm = (torch.arange(64)[:, None] - centres[None]).abs().min(1).values * dx
    column = (
        full.image[0, :, 0, :].abs().amax(1)
    )  # strongest response to impulse i anywhere
    in_gap = dist_mm >= t / 2 + dx / 2
    assert in_gap.sum() > 20 and column[in_gap].max() == 0
    on_centre = dist_mm < 1e-6
    assert on_centre.sum() == native.image.shape[-1] and (column[on_centre] > 0.4).all()


def test_kspace_truncation_cutoff():
    dx, res = 0.5, 4.0
    x = torch.zeros(1, 64, 64, 1)
    x[:, 16:48] = 1.0
    aff = _affine((dx, dx, 1.0))
    native = simulate_acquisition(x, AcquisitionParams(inplane_mm=res), aff)
    assert native.image.shape == (1, 8, 8, 1) and native.spacing[:2] == (res, res)
    assert native.meta["inplane_mm"] == (res, res)

    rise = {}
    for alpha in (0.0, 1.0):
        out = simulate_acquisition(
            x,
            AcquisitionParams(inplane_mm=res, kspace_window=alpha),
            aff,
            output_grid="input",
        )
        p = out.image[0, :, 0, 0].double()
        rise[alpha] = (_crossing(p, 0.9, 15.5) - _crossing(p, 0.1, 15.5)) * dx
        spec = torch.fft.fft(p).abs()
        k = torch.fft.fftfreq(64, d=dx).abs()
        assert (
            spec[k > 1 / (2 * res) + 1e-9].max() < 1e-4 * spec.max()
        )  # nothing beyond cut-off
    # Ideal low-pass edge (Si function): 10-90 % rise = 0.886 * resolution.
    assert rise[0.0] == pytest.approx(0.886 * res, rel=0.05)
    assert rise[1.0] > 1.5 * rise[0.0]


def test_rician_background_bias():
    x = torch.zeros(1, 32, 32, 32)
    x[:, 16:] = 1.0
    out = simulate_acquisition(
        x, AcquisitionParams(snr=20.0), generator=torch.Generator().manual_seed(0)
    )
    sigma = 1.0 / 20.0
    bg, fg = out.image[0, :16], out.image[0, 16:]
    assert bg.mean().item() == pytest.approx(sigma * math.sqrt(math.pi / 2), rel=0.02)
    assert bg.std().item() == pytest.approx(
        sigma * math.sqrt(2 - math.pi / 2), rel=0.03
    )
    assert fg.std().item() == pytest.approx(sigma, rel=0.03)
    assert out.image.min() >= 0


def test_snr_scales_with_voxel_volume():
    x = torch.zeros(1, 32, 32, 32)
    x[:, 16:] = 1.0
    params = AcquisitionParams(slice_thickness_mm=2.0, snr=20.0, snr_ref_voxel_mm3=1.0)
    out = simulate_acquisition(x, params, generator=torch.Generator().manual_seed(0))
    assert out.meta["snr"] == pytest.approx(40.0)
    assert out.image[0, :16].mean().item() == pytest.approx(
        math.sqrt(math.pi / 2) / 40.0, rel=0.03
    )


@pytest.mark.parametrize("profile", ["box", "gaussian"])
@pytest.mark.parametrize("grid", ["native", "input"])
def test_world_coordinates_preserved(profile, grid):
    img, aff, centre = _blob()
    params = AcquisitionParams(
        slice_axis=1,
        slice_thickness_mm=3.0,
        slice_profile=profile,
        inplane_mm=2.0,
        coverage_mm=30.0,
        coverage_offset_mm=2.0,
        rotation_deg=(8.0, -5.0, 12.0),
        translation_mm=(2.0, -3.0, 1.0),
    )
    out = simulate_acquisition(img, params, aff, output_grid=grid)
    assert torch.allclose(_world_centroid(out.image, out.affine), centre, atol=0.05)
    assert out.spacing == pytest.approx(tuple(out.affine[:3, :3].norm(dim=0).tolist()))
    expected = (2.0, 3.0, 2.0) if grid == "native" else (1.0, 1.2, 0.9)
    assert out.spacing == pytest.approx(expected)


def test_rigid_pose_round_trip():
    img, aff, _ = _blob(sigma_mm=6.0)
    rot, trans = (8.0, -5.0, 12.0), (2.0, -3.0, 1.0)
    posed, aff1 = rigid_pose(img, aff, rot, trans)
    back, aff2 = rigid_pose(posed, aff1, rot, trans, inverse=True)
    torch.testing.assert_close(aff2, aff, atol=1e-10, rtol=0)
    assert not torch.allclose(posed, img, atol=0.05)
    assert (back - img)[0, 8:32, 8:32, 8:32].abs().max() < 0.02


def test_seeded_randomness_reproducible():
    img, aff, _ = _blob(24)
    a, b, c = (RandomAcquisition(seed=s)(img, aff) for s in (7, 7, 8))
    assert (
        a.meta == b.meta
        and torch.equal(a.image, b.image)
        and torch.equal(a.affine, b.affine)
    )
    assert a.meta != c.meta
    g = [torch.Generator().manual_seed(1) for _ in range(2)]
    n1, n2 = (
        simulate_acquisition(img, AcquisitionParams(snr=10.0), generator=gi).image
        for gi in g
    )
    assert torch.equal(n1, n2)


def test_metadata():
    x = torch.rand(1, 32, 30, 28)
    aff = _affine((1.0, 1.0, 1.5))
    params = AcquisitionParams(
        slice_axis=0,
        slice_thickness_mm=2.0,
        slice_spacing_mm=3.0,
        inplane_mm=2.5,
        coverage_mm=20.0,
        snr=30.0,
    )
    out = simulate_acquisition(
        x, params, aff, generator=torch.Generator().manual_seed(0)
    )
    assert out.meta == {
        "slice_thickness_mm": 2.0,
        "slice_spacing_mm": 3.0,
        "gap_mm": 1.0,
        "inplane_mm": (30 / 12, 28 * 1.5 / 17),  # FOV / round(FOV / 2.5)
        "coverage_mm": 21.0,  # round(20 / 3) = 7 slices
        "slice_axis": 0,
        "snr": 30.0,
        "simulated": True,
    }
    assert out.image.shape == (1, 7, 12, 17)

    multi = simulate_acquisition(
        x, AcquisitionParams(slice_axis=(0, 2), slice_thickness_mm=(2.0, 3.0)), aff
    )
    assert multi.meta["slice_axis"] == (0, 2)
    assert multi.meta["slice_thickness_mm"] == (2.0, 3.0) and multi.meta["gap_mm"] == (
        0.0,
        0.0,
    )
    assert multi.meta["inplane_mm"] == (1.0,) and multi.image.shape == (1, 16, 30, 14)


def test_partial_coverage_slab():
    x = torch.ones(1, 16, 16, 40)
    out = simulate_acquisition(
        x,
        AcquisitionParams(slice_axis=2, coverage_mm=10.0, coverage_offset_mm=-8.0),
        output_grid="input",
    )
    covered = out.image[0, 8, 8] > 0
    assert covered.sum() == 10 and covered[7:17].all()  # slab centre 19.5 - 8 = 11.5


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16])
def test_dtype_and_batch(dtype):
    x = torch.rand(2, 1, 16, 16, 16, dtype=dtype)
    out = simulate_acquisition(
        x, AcquisitionParams(slice_thickness_mm=3.0, inplane_mm=2.0, snr=20.0)
    )
    assert out.image.dtype == dtype and out.image.shape == (2, 1, 8, 8, 5)


def test_random_params_in_range():
    sim = RandomAcquisition(
        slice_axes=(0, (1, 2)), thickness_mm=(2.0, 4.0), gap_mm=(0.0, 1.0), seed=0
    )
    for _ in range(10):
        p = sim.sample_params((32, 32, 32), (1.0, 1.0, 1.0))
        t = p.slice_thickness_mm
        assert 2.0 <= t <= 4.0 and t <= p.slice_spacing_mm <= t + 1.0
        assert all(abs(r) <= 10.0 for r in p.rotation_deg)
        cov = p.coverage_mm if isinstance(p.slice_axis, int) else p.coverage_mm[0]
        assert 0.6 * 32 <= cov <= 32
    out = sim(torch.rand(1, 20, 20, 20))
    assert out.meta["simulated"] is True
