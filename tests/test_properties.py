"""Property-based tests for SegResNet invariants, bug fixes, and historical regressions."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.sliding_window import sliding_window_inference
from medmlx_core.transforms import axis_codes, orient, spacing
from medmlx_core.typing import HostArray
from medmlx_core.volumes import read_monai_volume, write_volume
from reference_data import (
    bundle_fixture,
    mlx_weights,
    network_fixture,
    segresnet_spec,
    write_inputs,
)

from segresnet_mlx import medmlx, transforms
from segresnet_mlx._arrays import Float32Array
from segresnet_mlx._records import Runtime
from segresnet_mlx._runtime import import_mlx
from segresnet_mlx.medmlx import (
    BUNDLES,
    RENAL,
    WEIGHTS_NAME,
    Bundle,
    SpatialInverse,
    Volume,
    load_volume,
    postprocess_renal,
    postprocess_streaming,
    preprocess_renal,
    run,
)
from segresnet_mlx.network import SegResNet
from segresnet_mlx.predictor import BundlePredictor, SlidingWindowConfig
from segresnet_mlx.weights import load_network, required_shapes

if TYPE_CHECKING:
    from segresnet_mlx._types import Array

_UNIT_SCALES: dict[int, float] = {0: 1.0, 1: 1000.0, 2: 1.0, 3: 0.001}
_NIFTI1_XYZT_UNITS_OFFSET = 123


def _make_renal_inverse(shape: tuple[int, int, int]) -> tuple[SpatialInverse, tuple[int, int, int]]:
    data = np.zeros((1, *shape), dtype=np.float32)
    source_affine = np.eye(4, dtype=np.float64)
    oriented, oriented_affine = orient(data, source_affine, "LPS")
    resampled, resampled_affine = spacing(oriented, oriented_affine, (0.8, 0.8, 0.8))
    resampling = transforms.Resampling(oriented_affine, oriented.shape[1:])
    inverse = SpatialInverse(axis_codes(source_affine), resampling, resampled_affine)
    d, h, w = resampled.shape[1:]
    return inverse, (int(d), int(h), int(w))


@given(
    shape=st.tuples(st.integers(2, 5), st.integers(2, 5), st.integers(2, 5)),
    unit_code=st.sampled_from([0, 1, 2, 3, 4]),
    spacings=st.tuples(
        st.floats(0.5, 4.0, allow_nan=False, allow_infinity=False),
        st.floats(0.5, 4.0, allow_nan=False, allow_infinity=False),
        st.floats(0.5, 4.0, allow_nan=False, allow_infinity=False),
    ),
    seed=st.integers(0, 2**32 - 1),
)
@settings(max_examples=16, deadline=None)
def test_load_volume_single_decode_and_unit_conversion(
    shape: tuple[int, int, int],
    unit_code: int,
    spacings: tuple[float, float, float],
    seed: int,
) -> None:
    """load_volume matches read_monai_volume, converts units to mm, and rejects bad units."""
    rng = np.random.default_rng(seed)
    voxels = rng.uniform(-100.0, 100.0, size=shape).astype(np.float32)
    affine = np.diag([*spacings, 1.0]).astype(np.float64)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.nii"
        write_volume(path, voxels, affine, dtype=np.float32)
        raw = bytearray(path.read_bytes())
        raw[_NIFTI1_XYZT_UNITS_OFFSET] = unit_code
        original_bytes = bytes(raw)
        path.write_bytes(original_bytes)
        if unit_code not in _UNIT_SCALES:
            with pytest.raises(InvalidInputError):
                load_volume(path, "arterial")
            return
        loaded = load_volume(path, "arterial")
        reference = read_monai_volume(path, role="arterial")
        assert loaded.shape == shape
        assert loaded.data.dtype == np.float32
        assert loaded.data.flags.c_contiguous
        assert np.isfinite(loaded.data).all()
        np.testing.assert_array_equal(loaded.data, reference.data)
        np.testing.assert_array_equal(loaded.affine, reference.affine)
        np.testing.assert_allclose(
            loaded.affine[:3],
            affine[:3] * _UNIT_SCALES[unit_code],
            rtol=1e-6,
            atol=1e-6,
        )
        assert path.read_bytes() == original_bytes


@pytest.mark.mlx
@given(
    size=st.tuples(st.integers(1, 5), st.integers(1, 5), st.integers(1, 5)),
    pad_extra=st.tuples(st.integers(0, 4), st.integers(0, 4), st.integers(0, 4)),
    channels=st.integers(1, 3),
    sw_batch_size=st.integers(1, 2),
    overlap=st.sampled_from([0.0, 0.25, 0.5]),
    seed=st.integers(0, 2**32 - 1),
)
@settings(max_examples=16, deadline=None)
def test_single_window_padding_and_crop_equivalence(
    size: tuple[int, int, int],
    pad_extra: tuple[int, int, int],
    channels: int,
    sw_batch_size: int,
    overlap: float,
    seed: int,
) -> None:
    """Single-window constant fast path matches general sliding_window_inference."""
    mx = import_mlx()
    roi = tuple(s + e for s, e in zip(size, pad_extra, strict=True))
    roi_size = (roi[0], roi[1], roi[2])
    for s, r in zip(size, roi_size, strict=True):
        before, after = (r - s) // 2, (r - s + 1) // 2
        assert before + s + after == r
        assert 0 <= after - before <= 1

    rng = np.random.default_rng(seed)
    host = cast(Float32Array, rng.normal(size=(1, channels, *size)).astype(np.float32))

    def standin(values: Array) -> Array:
        shifted = mx.concatenate([values[:, :, 1:, :, :], values[:, :, :1, :, :]], axis=2)
        return values * 1.5 - 0.25 + shifted * 0.1

    def numpy_standin(patch: HostArray) -> Float32Array:
        return cast(Float32Array, np.asarray(standin(mx.array(patch)), dtype=np.float32))

    config = SlidingWindowConfig(
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        overlap=overlap,
        mode="constant",
        padding_mode="constant",
    )
    fast = BundlePredictor(standin, mx=mx).predict_logits(host, config, accumulation="numpy")
    reference = sliding_window_inference(
        host,
        roi_size,
        sw_batch_size,
        numpy_predictor := numpy_standin,
        overlap=overlap,
        mode="constant",
        padding_mode="constant",
        predictor_input="numpy",
    )
    del numpy_predictor
    assert fast.shape == reference.shape
    np.testing.assert_allclose(fast, reference, rtol=0, atol=1e-6)


@given(
    shape=st.tuples(st.integers(2, 4), st.integers(2, 4), st.integers(2, 4)),
    bg_fill=st.sampled_from([-1e5, -1.0, 0.0, 1.0, 1e5]),
    seed=st.integers(0, 2**32 - 1),
)
@settings(max_examples=16, deadline=None)
def test_background_skip_and_streaming_equivalence(
    shape: tuple[int, int, int],
    bg_fill: float,
    seed: int,
) -> None:
    """Channel 0 background logits do not affect postprocess_renal or postprocess_streaming."""
    inverse, resampled_shape = _make_renal_inverse(shape)
    rng = np.random.default_rng(seed)
    logits = cast(
        Float32Array, rng.uniform(-12.0, 12.0, size=(6, *resampled_shape)).astype(np.float32)
    )
    logits_alt = logits.copy()
    logits_alt[0] = np.float32(bg_fill)

    mask = postprocess_renal(logits, inverse)
    mask_alt = postprocess_renal(logits_alt, inverse)
    streamed = postprocess_streaming(logits, inverse)
    streamed_alt = postprocess_streaming(logits_alt, inverse)

    assert mask.dtype == np.float32
    assert mask.shape == shape
    np.testing.assert_array_equal(mask, mask_alt)
    np.testing.assert_array_equal(mask, streamed)
    np.testing.assert_array_equal(streamed, streamed_alt)
    assert set(np.unique(mask).tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}


@pytest.mark.mlx
@given(
    fixture_name=st.sampled_from(["segresnet_no_decoder", "segresnet_deconv"]),
    key_index=st.integers(0, 1000),
    corruption=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    seed=st.integers(0, 2**32 - 1),
)
@settings(max_examples=12, deadline=None)
def test_load_network_rejects_nonfinite_weights_property(
    fixture_name: str,
    key_index: int,
    corruption: float,
    seed: int,
) -> None:
    """Non-finite values in any parameter tensor cause load_network to reject the file."""
    mx = import_mlx()
    spec, arrays, _ = network_fixture(fixture_name)
    names = sorted(required_shapes(spec))
    target_key = names[key_index % len(names)]
    weights = mlx_weights(arrays, mx)
    corrupted = np.array(weights[target_key], dtype=np.float32, copy=True)
    rng = np.random.default_rng(seed)
    flat_idx = int(rng.integers(0, corrupted.size))
    corrupted.flat[flat_idx] = np.float32(corruption)
    weights[target_key] = mx.array(corrupted)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "nonfinite.safetensors"
        mx.save_safetensors(str(dest), weights)
        with pytest.raises(AssetNotReadyError):
            load_network(dest, spec=spec)


@given(
    shape=st.tuples(st.integers(3, 5), st.integers(3, 5), st.integers(3, 5)),
    delta_axis=st.integers(0, 2),
)
@settings(max_examples=12, deadline=None)
def test_preprocess_renal_checks_exact_integer_shape(
    shape: tuple[int, int, int],
    delta_axis: int,
) -> None:
    """Mismatched oriented integer shapes do not alias first_shape via float tolerance."""
    affine = np.eye(4, dtype=np.float64)
    other_shape_list = list(shape)
    other_shape_list[delta_axis] += 1
    other_shape = (other_shape_list[0], other_shape_list[1], other_shape_list[2])
    vol0 = Volume(Path("a.nii.gz"), shape, affine, np.zeros(shape, dtype=np.float32))
    vol1 = Volume(Path("b.nii.gz"), other_shape, affine, np.zeros(other_shape, dtype=np.float32))
    with pytest.raises(ValueError):
        preprocess_renal([vol0, vol1])

    near_affine = np.diag([1.0 + 5e-4, 1.0, 1.0, 1.0]).astype(np.float64)
    vol_match = Volume(Path("c.nii.gz"), shape, near_affine, np.zeros(shape, dtype=np.float32))
    image, _ = preprocess_renal([vol0, vol_match])
    assert image.shape[:2] == (1, 2)


@given(
    channels=st.integers(0, 1),
    spatial=st.tuples(st.integers(2, 4), st.integers(2, 4), st.integers(2, 4)),
)
@settings(max_examples=6, deadline=None)
def test_postprocess_rejects_missing_foreground_channels(
    channels: int,
    spatial: tuple[int, int, int],
) -> None:
    """postprocess_streaming and postprocess_renal guard logits.shape[0] <= 1."""
    inverse, resampled_shape = _make_renal_inverse(spatial)
    logits = np.zeros((channels, *resampled_shape), dtype=np.float32)
    with pytest.raises(ValueError):
        postprocess_streaming(logits, inverse)
    with pytest.raises(ValueError):
        postprocess_renal(logits, inverse)


@pytest.mark.mlx
@given(
    seed=st.integers(0, 2**32 - 1),
    bad_value=st.sampled_from([None, -1.0, 6.0, 0.5, float("nan"), float("inf")]),
)
@settings(max_examples=12, deadline=None)
def test_run_mask_validation_and_labels_present_contract(
    seed: int,
    bad_value: float | None,
) -> None:
    """run validates bundle labels in one pass and rejects out-of-contract masks."""
    mx = import_mlx()
    arrays, _ = bundle_fixture("renal")
    spec = segresnet_spec(json.loads(str(arrays["runner::spec"])))
    rng = np.random.default_rng(seed)

    def dummy_predict(
        network: SegResNet, image: Float32Array, config: Bundle
    ) -> tuple[Float32Array, Runtime]:
        del network, config
        return np.zeros((1, 6, *image.shape[2:]), dtype=np.float32), {
            "device": "gpu",
            "peak_bytes": 0,
        }

    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        root = Path(tmp)
        mp.setitem(BUNDLES, RENAL, replace(BUNDLES[RENAL], spec=spec, roi_size=(8, 8, 8)))
        weights = root / "weights"
        weights.mkdir()
        mx.save_safetensors(
            str(weights / WEIGHTS_NAME), mlx_weights(arrays, mx, "runner::weight::")
        )
        inputs = write_inputs(root, "renal", "axis")
        ref_shape = arrays["axis::runner_mask"].shape
        mask = cast(Float32Array, rng.integers(0, 6, size=ref_shape).astype(np.float32))
        if bad_value is not None:
            mask.flat[int(rng.integers(0, mask.size))] = np.float32(bad_value)

        def dummy_postprocess(_logits: Float32Array, _inverse: SpatialInverse) -> Float32Array:
            return mask

        mp.setattr(medmlx, "predict", dummy_predict)
        mp.setattr(medmlx, "postprocess_renal", dummy_postprocess)
        if bad_value is None:
            result = run(
                image_paths=inputs, weights_path=str(weights), output_dir=str(root / "out")
            )
            assert result["details"]["labels_present"] == sorted(int(v) for v in np.unique(mask))
        else:
            with pytest.raises(ModelExecutionError):
                run(image_paths=inputs, weights_path=str(weights), output_dir=str(root / "out"))
