"""The original MONAI bundle transforms and NIfTI writer on seeded inputs."""

from __future__ import annotations

from itertools import permutations, product
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from fixture_contracts import from_numpy
from medmlx_core.volumes import read_volume, write_volume
from reference_data import (
    BUNDLE_INPUT_KEYS,
    FIXTURES,
    bundle_fixture,
    load_fixture,
    write_inputs,
)

from segresnet_mlx import medmlx, transforms
from segresnet_mlx._arrays import MaskArray
from segresnet_mlx.medmlx import BUNDLES

RENAL = "renalStructures_CECT_segmentation"
CASES = ("axis", "flipped", "oblique")
RENAL_KEYS = BUNDLE_INPUT_KEYS["renal"]


@pytest.mark.parametrize("separable", [False, True])
def test_trilinear_rounding_at_float32_midpoint(separable: bool) -> None:
    """Fusing corner accumulation prevents a one-ULP change in network input."""
    import torch.nn.functional as functional

    data = np.broadcast_to(
        np.array([-528.2138061523438, -508.7498474121094], dtype=np.float32),
        (1, 2, 2, 2),
    ).copy()
    # A two-voxel intensity ramp and subvoxel coordinates put the unfused sum
    # exactly at a float32 midpoint. The fused sum lies one float64 ULP above it.
    grid = np.array(
        [127.2 - 127 - 0.5, 272.7935916750003 - 272 - 0.5, 464.4863858250004 - 464 - 0.5],
        dtype=np.float64,
    )
    expected = (
        functional.grid_sample(
            from_numpy(data[None].astype(np.float64)),
            from_numpy(grid[None, None, None, None]),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        .numpy()[0]
        .astype(np.float32)
    )
    affine = np.eye(4)
    affine[:3, 3] = grid[::-1] + 0.5
    if not separable:
        affine[0, 1] = 0.125
    record = transforms.Resampling(affine, (1, 1, 1))
    actual, _ = transforms.invert_spacing(data, np.eye(4), record)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dense_near_zero", (False, True))
def test_sigmoid_avoids_overflow_and_preserves_source_threshold_rounding(
    dense_near_zero: bool,
) -> None:
    """Compare extreme sigmoid values and threshold decisions with Torch."""
    limit = np.finfo(np.float32).max
    values = np.array(
        [-limit, -1000, -100, -90, -80, -1, -1e-7, 0, 1e-7, 1, 80, 90, 100, limit],
        dtype=np.float32,
    )
    rng = np.random.default_rng(17)
    near = rng.uniform(-1e-6, 0, 4096).astype(np.float32)
    if dense_near_zero:
        values = np.concatenate((near, values))
    else:
        far = rng.uniform(-1200, 1200, 4096).astype(np.float32)
        values = np.concatenate((far, values, near[:32]))
    expected = from_numpy(values).sigmoid().numpy()
    with np.errstate(over="raise", invalid="raise"):
        actual = transforms.sigmoid(values)
        mask = transforms.sigmoid_threshold_mask(values)
    assert actual.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(mask, expected >= 0.5)


@pytest.mark.parametrize("case", CASES)
def test_renal_transforms_match_the_bundle(tmp_path: Path, case: str) -> None:
    """Compare renal preprocessing and inverse labels with recorded bundle cases."""
    arrays, _ = bundle_fixture("renal")
    paths = write_inputs(tmp_path, "renal", case)
    volumes = medmlx.load_inputs([(role, paths[role]) for role in RENAL_KEYS])
    image, inverse = medmlx.preprocess_renal(volumes)
    assert image.dtype == np.float32
    # Torch and NumPy resampling/scaling need numerical parity, not identical
    # floating-point evaluation. Allow one float32 rounding unit on the unit range.
    assert np.allclose(image[0], arrays[f"{case}::image"], rtol=0, atol=np.finfo(np.float32).eps)
    mask = medmlx.postprocess_renal(arrays[f"{case}::logits"].astype(np.float32), inverse)
    streamed = medmlx.postprocess_streaming(arrays[f"{case}::logits"].astype(np.float32), inverse)
    np.testing.assert_array_equal(streamed, mask)
    assert mask.dtype == np.float32
    assert np.array_equal(mask, arrays[f"{case}::mask"])


def test_mask_file_matches_the_bundle_writer(tmp_path: Path) -> None:
    """Compare saved label values, dtype, affine, and form codes with MONAI."""
    arrays, saved = bundle_fixture("renal")
    for case in CASES:
        reference = read_volume(
            write_inputs(tmp_path, "renal", case)[BUNDLES[RENAL].channels[0]]
        )
        path = tmp_path / f"{case}.nii.gz"
        write_volume(
            path,
            cast(MaskArray, arrays[f"{case}::mask"]),
            reference.affine,
            dtype=BUNDLES[RENAL].output_dtype,
        )
        written = read_volume(path, dtype=None)
        assert str(written.data.dtype) == saved[case]["dtype"]
        assert list(written.data.shape) == saved[case]["shape"]
        assert written.qform_code == saved[case]["qform_code"]
        assert written.sform_code == saved[case]["sform_code"]
        assert np.allclose(written.affine, saved[case]["affine"], rtol=0, atol=1e-6)
        assert np.array_equal(written.data, arrays[f"{case}::mask"])


@pytest.mark.parametrize("forms", ["disagree", "unset", "sform_spacing"])
def test_loader_uses_the_upstream_nibabel_affine(tmp_path: Path, forms: str) -> None:
    """Compare NIfTI data and selected affine with the recorded MONAI reader."""
    arrays, _ = load_fixture(FIXTURES / "nifti_reader.npz")
    path = tmp_path / f"{forms}.nii.gz"
    path.write_bytes(arrays[f"{forms}::nifti"].tobytes())
    original = path.read_bytes()
    volume = medmlx.load_volume(path, "arterial_path")
    assert np.array_equal(volume.affine, arrays[f"{forms}::affine"])
    assert np.array_equal(volume.data, arrays[f"{forms}::data"])
    assert path.read_bytes() == original


def test_phases_and_labels_keep_their_voxels_at_45_degrees_of_obliquity() -> None:
    """Two voxel axes are equally close to L, so rounding picks each phase's axis codes."""
    turn, tilt = np.deg2rad(45), np.deg2rad(20)
    directions = np.array(
        [[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]
    ) @ np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    source = np.random.default_rng(3).integers(0, 6, (3, 4, 5)).astype(np.float32)
    data = np.float32(-1000) + source * np.float32(400)
    for order in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            affine = np.eye(4)
            affine[:3, :3] = directions[:, order] * signs * 0.8
            affine[:3, 3] = (-50.0, 30.0, -700.0)
            # A qform and an sform of one grid differ by about this much once stored.
            turned = affine.copy()
            turned[:3, :3] += np.sign(affine[:3, :3]) * [[1e-7], [-1e-7], [0]]
            volumes = [
                medmlx.Volume(Path("phase.nii.gz"), (3, 4, 5), grid, data)
                for grid in (affine, turned, 2 * affine - turned)
            ]
            image, inverse = medmlx.preprocess_renal(volumes)
            case = f"{order} {signs}"
            np.testing.assert_array_equal(image[0, 1], image[0, 0], err_msg=case)
            np.testing.assert_array_equal(image[0, 2], image[0, 0], err_msg=case)
            classes = np.arange(6)[:, None, None, None]
            logits = np.where(classes == np.rint(image[0, :1] * 5), np.float32(4), np.float32(-4))
            for restore in (medmlx.postprocess_renal, medmlx.postprocess_streaming):
                np.testing.assert_array_equal(restore(logits, inverse), source, err_msg=case)
