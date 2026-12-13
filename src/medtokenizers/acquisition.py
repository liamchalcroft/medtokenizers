"""Physics-based MRI acquisition simulation.

Re-acquires a (high-resolution) volume with new geometry: slice profile and
slice spacing (with gaps), in-plane k-space truncation, partial slab coverage,
Rician noise and rigid pose. Every output carries its new affine, spacing and an
acquisition metadata dict, so generative models can condition on, and intervene
over, acquisition parameters ("the same scan acquired at 5 mm slices").

Only geometry, resolution, noise and pose change; contrast never does. A
degraded 3D acquisition is still a 3D acquisition (``simulated=True``): this
module does not emulate the different contrast of 2D sequences.

Two layers: :func:`simulate_acquisition` applies explicit
:class:`AcquisitionParams`, and :class:`RandomAcquisition` samples them from
ranges with a seedable generator.

Images are ``[C, X, Y, Z]`` or ``[B, C, X, Y, Z]`` (one parameter set per call),
with non-negative magnitude intensities. The affine maps voxel indices
``(x, y, z)`` to world mm. The input is treated as noise-free.

References:
    Iglesias et al., "Joint super-resolution and synthesis of 1 mm isotropic
    MP-RAGE volumes from clinical MRI exams with scans of different orientation,
    resolution and contrast", NeuroImage 2021 (SynthSR).
    Billot et al., "SynthSeg: Segmentation of brain MRI scans of any contrast
    and resolution without retraining", Medical Image Analysis 2023.
    Gudbjartsson & Patz, "The Rician distribution of noisy MRI data",
    Magnetic Resonance in Medicine 1995.
    Haacke et al., "Magnetic Resonance Imaging: Physical Principles and
    Sequence Design", Wiley 1999 (SNR proportional to voxel volume).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np
import torch
from torch.nn import functional as nnf

PerAxis = Union[float, Sequence[float]]


@dataclass(frozen=True)
class AcquisitionParams:
    """Explicit acquisition parameters. Lengths are in mm and angles in degrees.

    ``None`` means "same as the input", so ``AcquisitionParams()`` is the identity.

    Attributes:
        slice_axis: Spatial axis (0, 1 or 2) acquired as slices, or a tuple of
            axes to degrade several at once. The remaining axes are in-plane.
        slice_thickness_mm: Slice profile width: box width or Gaussian FWHM.
        slice_spacing_mm: Distance between slice centres (default: the
            thickness). If it exceeds the thickness, the difference is a gap.
        slice_profile: ``"box"`` or ``"gaussian"``.
        inplane_mm: Nominal in-plane resolution (FOV / matrix), set by k-space
            truncation of every in-plane axis.
        kspace_window: Tukey alpha of the apodisation over the retained k-space
            (0 = rectangular, 1 = Hann).
        coverage_mm: Slab extent along the slice axis, rounded to a whole number
            of slices. ``None`` covers the field of view.
        coverage_offset_mm: Offset of the slab centre from the FOV centre.
        snr: Mean foreground intensity of the input divided by the noise sigma.
            ``None`` adds no noise.
        snr_ref_voxel_mm3: If set, ``snr`` applies to a voxel of this volume and
            scales linearly with the acquired voxel volume.
        rotation_deg: Rotation of the acquisition grid about the FOV centre
            (Euler angles about axes 0, 1, 2, applied as R = R2 @ R1 @ R0).
        translation_mm: Translation of the acquisition grid.

    The slice parameters accept a scalar or one value per slice axis.
    """

    slice_axis: Union[int, tuple[int, ...]] = 2
    slice_thickness_mm: Optional[PerAxis] = None
    slice_spacing_mm: Optional[PerAxis] = None
    slice_profile: Literal["box", "gaussian"] = "box"
    inplane_mm: Optional[float] = None
    kspace_window: float = 0.0
    coverage_mm: Optional[PerAxis] = None
    coverage_offset_mm: PerAxis = 0.0
    snr: Optional[float] = None
    snr_ref_voxel_mm3: Optional[float] = None
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Acquisition:
    """Output of :func:`simulate_acquisition`.

    ``affine`` is a float64 CPU ``[4, 4]`` tensor for ``image``'s grid, and
    ``spacing`` holds its column norms. The keys of ``meta`` are
    ``slice_thickness_mm``, ``slice_spacing_mm``, ``gap_mm`` (negative means
    overlapping slices), ``inplane_mm`` (one value per in-plane axis),
    ``coverage_mm``, ``slice_axis``, ``snr`` (``None`` if noise-free) and
    ``simulated``. Slice values are floats for an int ``slice_axis`` and tuples
    for a tuple of axes.
    """

    image: torch.Tensor
    affine: torch.Tensor
    spacing: tuple[float, float, float]
    meta: dict


def simulate_acquisition(
    image: torch.Tensor,
    params: Optional[AcquisitionParams] = None,
    affine: Union[torch.Tensor, np.ndarray, None] = None,
    output_grid: Literal["native", "input"] = "native",
    generator: Optional[torch.Generator] = None,
) -> Acquisition:
    """Simulate re-acquiring ``image`` with ``params``.

    The steps run in physical order. The pose resamples the anatomy into the
    acquisition frame. Each slice axis integrates a box or Gaussian profile over
    the input voxels and samples it at the slice spacing within the slab. Each
    in-plane axis crops k-space to the new matrix, with optional apodisation.
    Complex Gaussian noise then gives a Rician magnitude image.

    Args:
        image: ``[C, X, Y, Z]`` or ``[B, C, X, Y, Z]`` float tensor, on any device.
        params: Acquisition parameters (default: identity).
        affine: Input voxel-to-world ``[4, 4]`` affine (default: identity).
        output_grid: ``"native"`` returns the acquired grid. ``"input"``
            interpolates it back to the input's shape and spacing: linear across
            slices (zero outside the slab), zero-filled in k-space in-plane.
            The pose is kept.
        generator: Random generator for the noise.
    """
    if image.ndim not in (4, 5):
        raise ValueError(
            f"expected [C, X, Y, Z] or [B, C, X, Y, Z], got {tuple(image.shape)}"
        )
    if output_grid not in ("native", "input"):
        raise ValueError(
            f"output_grid must be 'native' or 'input', got {output_grid!r}"
        )
    params = params or AcquisitionParams()
    work = torch.float64 if image.dtype == torch.float64 else torch.float32
    x = image.to(work)
    shape = tuple(x.shape[-3:])
    slice_axes = _as_axes(params.slice_axis)
    inplane_axes = [a for a in range(3) if a not in slice_axes]
    if params.inplane_mm is not None and not inplane_axes:
        raise ValueError("inplane_mm needs at least one in-plane axis")

    if params.snr is not None:  # reference signal from the input foreground
        flat = x.flatten(-3)
        fg = flat > flat.mean(-1, keepdim=True)
        ref = (flat * fg).sum(-1) / fg.sum(-1).clamp_min(1)

    x, aff = rigid_pose(x, affine, params.rotation_deg, params.translation_mm)
    spacing = _spacing(aff)
    scale, offset, res, upsample = [1.0] * 3, [0.0] * 3, list(spacing), []
    thick, step, cover = [], [], []

    k_ax = len(slice_axes)
    for a, t, s, cov, off in zip(
        slice_axes,
        _per_axis(params.slice_thickness_mm, k_ax),
        _per_axis(params.slice_spacing_mm, k_ax),
        _per_axis(params.coverage_mm, k_ax),
        _per_axis(params.coverage_offset_mm, k_ax),
    ):
        n, dx = shape[a], spacing[a]
        t = dx if t is None else float(t)
        s = t if s is None else float(s)
        cov = n * dx if cov is None else float(cov)
        if t <= 0 or s <= 0 or cov <= 0:
            raise ValueError("slice thickness, spacing and coverage must be positive")
        k = max(1, round(cov / s))
        centres = (
            (n - 1) / 2
            + off / dx
            + (torch.arange(k, dtype=torch.float64) - (k - 1) / 2) * (s / dx)
        )
        x = _apply_matrix(
            x, a, _profile_matrix(centres, n, t / dx, params.slice_profile)
        )
        upsample.append((a, _interp_matrix(centres, n, s / dx)))
        scale[a], offset[a], res[a] = s / dx, float(centres[0]), t
        thick.append(t)
        step.append(s)
        cover.append(k * s)

    matrix = {}
    for a in inplane_axes if params.inplane_mm is not None else ():
        n = shape[a]
        m = min(n, max(1, round(n * spacing[a] / params.inplane_mm)))
        x = _fourier_resize(x, a, m, params.kspace_window)
        matrix[a] = m
        scale[a], res[a] = n / m, n * spacing[a] / m

    snr = None
    if params.snr is not None:
        snr = float(params.snr)
        if params.snr_ref_voxel_mm3 is not None:
            snr *= math.prod(res) / params.snr_ref_voxel_mm3
        sigma = (ref / snr)[..., None, None, None].to(x.device)
        dev = generator.device if generator is not None else x.device
        noise = torch.randn(
            (2, *x.shape), generator=generator, device=dev, dtype=work
        ).to(x.device)
        x = torch.complex(x + sigma * noise[0], sigma * noise[1])

    if output_grid == "input":
        for a, interp in upsample:
            x = _apply_matrix(x, a, interp)
        for a in matrix:
            x = _fourier_resize(x, a, shape[a])
    else:
        to_native = torch.eye(4, dtype=torch.float64)
        to_native[:3, :3] = torch.diag(torch.tensor(scale, dtype=torch.float64))
        to_native[:3, 3] = torch.tensor(offset, dtype=torch.float64)
        aff = aff @ to_native

    x = x.abs() if x.is_complex() else x
    out = x.to(image.dtype) if image.is_floating_point() else x
    one = isinstance(params.slice_axis, int)
    fmt = (lambda v: v[0]) if one else tuple
    meta = {
        "slice_thickness_mm": fmt(thick),
        "slice_spacing_mm": fmt(step),
        "gap_mm": fmt([s - t for s, t in zip(step, thick)]),
        "inplane_mm": tuple(res[a] for a in inplane_axes),
        "coverage_mm": fmt(cover),
        "slice_axis": slice_axes[0] if one else slice_axes,
        "snr": snr,
        "simulated": True,
    }
    return Acquisition(out, aff, _spacing(aff), meta)


def rigid_pose(
    image: torch.Tensor,
    affine: Union[torch.Tensor, np.ndarray, None] = None,
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    translation_mm: Sequence[float] = (0.0, 0.0, 0.0),
    inverse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate and translate the voxel grid rigidly about the FOV centre.

    Anatomy keeps its world position. The image is resampled trilinearly
    (zero padding), and the new affine is ``affine @ T``, where ``T`` maps new
    voxel indices to old ones. ``inverse=True`` applies ``T^-1``, which undoes
    a pose with the same arguments.

    Returns:
        ``(image, affine)``, with the affine as a float64 CPU tensor.
    """
    aff = _as_affine(affine)
    if not any(rotation_deg) and not any(translation_mm):
        return image, aff
    shape = image.shape[-3:]
    d = torch.diag(torch.tensor(_spacing(aff), dtype=torch.float64))
    c = (torch.tensor(shape, dtype=torch.float64) - 1) / 2
    lin = torch.linalg.solve(d, _euler(rotation_deg) @ d)
    t_mat = torch.eye(4, dtype=torch.float64)
    t_mat[:3, :3] = lin
    t_mat[:3, 3] = (
        c
        + torch.linalg.solve(d, torch.tensor(translation_mm, dtype=torch.float64))
        - lin @ c
    )
    if inverse:
        t_mat = torch.linalg.inv(t_mat)

    idx = torch.stack(
        torch.meshgrid(
            *(torch.arange(n, dtype=torch.float64) for n in shape), indexing="ij"
        ),
        -1,
    )
    src = idx @ t_mat[:3, :3].T + t_mat[:3, 3]
    grid = 2 * src / (torch.tensor(shape, dtype=torch.float64) - 1).clamp_min(1) - 1
    grid = grid.flip(-1).to(image.device, image.dtype)  # grid_sample wants (z, y, x)
    x = image if image.ndim == 5 else image[None]
    out = nnf.grid_sample(
        x,
        grid[None].expand(x.shape[0], *grid.shape),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return (out if image.ndim == 5 else out[0]), aff @ t_mat


class RandomAcquisition:
    """Sample :class:`AcquisitionParams` from ranges and apply them.

    Ranges are ``(low, high)`` and sampled uniformly. Setting one to ``None``
    disables that component. Draws come from a private generator, so the same
    ``seed`` reproduces the same parameters and noise on a given device.

    Args:
        slice_axes: Choices for the slice axis; an entry may be a tuple of axes.
        thickness_mm: Slice thickness range.
        gap_mm: Gap range, giving spacing = thickness + gap. Negative values overlap slices.
        slice_profiles: Choices for the slice profile.
        inplane_mm: In-plane resolution range.
        kspace_window: Tukey alpha range.
        coverage_fraction: Slab extent as a fraction of the FOV. The slab is
            placed at random within the FOV.
        snr: SNR range.
        snr_ref_voxel_mm3: See :class:`AcquisitionParams`.
        rotation_deg: Maximum absolute rotation per axis.
        translation_mm: Maximum absolute translation per axis.
        output_grid: See :func:`simulate_acquisition`.
        seed: Seed for the generator.

    Example:
        >>> sim = RandomAcquisition(slice_axes=(2,), thickness_mm=(3.0, 6.0), seed=0)
        >>> out = sim(volume, affine)  # out.image, out.affine, out.spacing, out.meta
    """

    def __init__(
        self,
        slice_axes: Sequence[Union[int, tuple[int, ...]]] = (0, 1, 2),
        thickness_mm: Optional[tuple[float, float]] = (1.0, 6.0),
        gap_mm: Optional[tuple[float, float]] = (0.0, 1.0),
        slice_profiles: Sequence[str] = ("box", "gaussian"),
        inplane_mm: Optional[tuple[float, float]] = (1.0, 2.0),
        kspace_window: Optional[tuple[float, float]] = (0.0, 0.5),
        coverage_fraction: Optional[tuple[float, float]] = (0.6, 1.0),
        snr: Optional[tuple[float, float]] = (20.0, 100.0),
        snr_ref_voxel_mm3: Optional[float] = None,
        rotation_deg: Optional[float] = 10.0,
        translation_mm: Optional[float] = 5.0,
        output_grid: Literal["native", "input"] = "native",
        seed: Optional[int] = None,
    ):
        self.slice_axes = list(slice_axes)
        self.thickness_mm, self.gap_mm, self.slice_profiles = (
            thickness_mm,
            gap_mm,
            list(slice_profiles),
        )
        self.inplane_mm, self.kspace_window = inplane_mm, kspace_window
        self.coverage_fraction, self.snr, self.snr_ref_voxel_mm3 = (
            coverage_fraction,
            snr,
            snr_ref_voxel_mm3,
        )
        self.rotation_deg, self.translation_mm = rotation_deg, translation_mm
        self.output_grid = output_grid
        self.generator = torch.Generator()
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

    def _uniform(self, lo: float, hi: float) -> float:
        return (
            lo
            + (hi - lo)
            * torch.rand((), generator=self.generator, dtype=torch.float64).item()
        )

    def _choice(self, options: Sequence):
        return options[int(torch.randint(len(options), (), generator=self.generator))]

    def sample_params(
        self, shape: Sequence[int], spacing: Sequence[float]
    ) -> AcquisitionParams:
        """Draw parameters for a volume with spatial ``shape`` and ``spacing`` (mm)."""
        u, axis = self._uniform, self._choice(self.slice_axes)
        axes = _as_axes(axis)
        t = u(*self.thickness_mm) if self.thickness_mm else None
        s = t + u(*self.gap_mm) if t is not None and self.gap_mm else None
        cov, off = None, 0.0
        if self.coverage_fraction:
            fov = [shape[a] * spacing[a] for a in axes]
            frac = [u(*self.coverage_fraction) for _ in axes]
            cov = [f * L for f, L in zip(frac, fov)]
            off = [u(-0.5, 0.5) * (1 - f) * L for f, L in zip(frac, fov)]
            if isinstance(axis, int):
                cov, off = cov[0], off[0]
        r, tr = self.rotation_deg or 0.0, self.translation_mm or 0.0
        return AcquisitionParams(
            slice_axis=axis,
            slice_thickness_mm=t,
            slice_spacing_mm=s,
            slice_profile=self._choice(self.slice_profiles),
            inplane_mm=u(*self.inplane_mm)
            if self.inplane_mm and len(axes) < 3
            else None,
            kspace_window=u(*self.kspace_window) if self.kspace_window else 0.0,
            coverage_mm=cov,
            coverage_offset_mm=off,
            snr=u(*self.snr) if self.snr else None,
            snr_ref_voxel_mm3=self.snr_ref_voxel_mm3,
            rotation_deg=tuple(u(-r, r) for _ in range(3)),
            translation_mm=tuple(u(-tr, tr) for _ in range(3)),
        )

    def __call__(
        self, image: torch.Tensor, affine: Union[torch.Tensor, np.ndarray, None] = None
    ) -> Acquisition:
        aff = _as_affine(affine)
        params = self.sample_params(image.shape[-3:], _spacing(aff))
        noise_gen = torch.Generator(device=image.device)
        noise_gen.manual_seed(int(torch.randint(2**62, (), generator=self.generator)))
        return simulate_acquisition(image, params, aff, self.output_grid, noise_gen)


def _as_axes(axis: Union[int, Sequence[int]]) -> tuple[int, ...]:
    axes = (axis,) if isinstance(axis, int) else tuple(int(a) for a in axis)
    if not axes or len(set(axes)) != len(axes) or any(a not in (0, 1, 2) for a in axes):
        raise ValueError(f"slice_axis must be distinct axes in (0, 1, 2), got {axis}")
    return axes


def _per_axis(value, k: int) -> list:
    if value is None or isinstance(value, (int, float)):
        return [value] * k
    if len(value) != k:
        raise ValueError(f"expected {k} per-axis values, got {value}")
    return list(value)


def _as_affine(affine) -> torch.Tensor:
    if affine is None:
        return torch.eye(4, dtype=torch.float64)
    return torch.as_tensor(affine, dtype=torch.float64).cpu().clone()


def _spacing(aff: torch.Tensor) -> tuple[float, float, float]:
    return tuple(aff[:3, :3].norm(dim=0).tolist())


def _euler(deg: Sequence[float]) -> torch.Tensor:
    rot = torch.eye(3, dtype=torch.float64)
    for axis, angle in enumerate(deg):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        i, j = [a for a in range(3) if a != axis]
        rot_a = torch.eye(3, dtype=torch.float64)
        rot_a[i, i], rot_a[i, j], rot_a[j, i], rot_a[j, j] = c, -s, s, c
        rot = rot_a @ rot
    return rot


def _apply_matrix(x: torch.Tensor, axis: int, w_mat: torch.Tensor) -> torch.Tensor:
    """Apply ``W`` of shape ``[out, in]`` along spatial ``axis``."""
    dim = x.ndim - 3 + axis
    return (x.movedim(dim, -1) @ w_mat.T.to(x.device, x.dtype)).movedim(-1, dim)


def _profile_matrix(
    centres: torch.Tensor, n: int, width: float, profile: str
) -> torch.Tensor:
    """Slice-profile weights ``[k, n]``: the profile integrated over each input voxel."""
    u = (torch.arange(n + 1, dtype=torch.float64) - 0.5)[None] - centres[:, None]
    if profile == "box":
        cdf = (u / width + 0.5).clamp(0, 1)
    elif profile == "gaussian":
        sigma = width / (2 * math.sqrt(2 * math.log(2)))
        cdf = 0.5 * (1 + torch.erf(u / (sigma * math.sqrt(2))))
    else:
        raise ValueError(f"slice_profile must be 'box' or 'gaussian', got {profile!r}")
    return cdf[:, 1:] - cdf[:, :-1]


def _interp_matrix(centres: torch.Tensor, n: int, step: float) -> torch.Tensor:
    """Linear interpolation ``[n, k]`` from slices back to the input grid, zero outside the slab."""
    k = len(centres)
    p = (torch.arange(n, dtype=torch.float64) - centres[0]) / step
    interp = (
        1 - (p.clamp(0, k - 1)[:, None] - torch.arange(k, dtype=torch.float64)).abs()
    ).clamp_min(0)
    return interp * ((p >= -0.5) & (p <= k - 0.5))[:, None]


def _fourier_resize(
    x: torch.Tensor, axis: int, m: int, alpha: float = 0.0
) -> torch.Tensor:
    """Crop (``m < n``, with a Tukey window) or zero-pad (``m > n``) k-space along ``axis``.

    Native sample ``j`` lies at input index ``j * n / m``. The even-length
    Nyquist bin is split symmetrically, so real input stays real.
    """
    dim = x.ndim - 3 + axis
    n = x.shape[dim]
    if m == n and alpha == 0:
        return x
    spec = torch.fft.fftshift(torch.fft.fft(x, dim=dim), dim=dim)
    view = [1] * x.ndim
    view[dim] = -1
    if m <= n:
        r = (torch.arange(n, device=x.device, dtype=x.real.dtype) - n // 2).abs() / (
            m / 2
        )
        w = (
            torch.ones_like(r)
            if alpha <= 0
            else 0.5 * (1 + torch.cos(math.pi * ((r - 1 + alpha) / alpha).clamp(0, 1)))
        )
        w = torch.where(r > 1, 0.0, torch.where(r == 1, 0.5 * w, w))
        spec = spec * w.view(view)
        kept = spec.narrow(dim, n // 2 - m // 2, m).clone()
        if m % 2 == 0 and m < n:  # fold +m/2 onto -m/2
            kept.narrow(dim, 0, 1).add_(spec.narrow(dim, n // 2 + m // 2, 1))
    else:
        shp = list(spec.shape)
        shp[dim] = m
        kept = spec.new_zeros(shp)
        lo = m // 2 - n // 2
        kept.narrow(dim, lo, n).copy_(spec)
        if n % 2 == 0:  # split -n/2 into +-n/2
            half = spec.narrow(dim, 0, 1) / 2
            kept.narrow(dim, lo, 1).copy_(half)
            kept.narrow(dim, m // 2 + n // 2, 1).copy_(half)
    y = torch.fft.ifft(torch.fft.ifftshift(kept, dim=dim), dim=dim) * (m / n)
    return y if x.is_complex() else y.real
