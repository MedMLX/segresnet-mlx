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
from hypothesis.extra import numpy as hnp
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.runtime import import_mlx
from medmlx_core.sliding_window import sliding_window_inference
from medmlx_core.transforms import axis_codes, orient, spacing
from medmlx_core.typing import HostArray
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
from segresnet_mlx.medmlx import (
    BUNDLES,
    RENAL,
    WEIGHTS_NAME,
    Bundle,
    SpatialInverse,
    Volume,
    postprocess_renal,
    postprocess_streaming,
    preprocess_renal,
    run,
)
from segresnet_mlx.network import SegResNet
from segresnet_mlx.predictor import BundlePredictor, SlidingWindowConfig
from segresnet_mlx.weights import load_network, required_shapes

if TYPE_CHECKING:
    from medmlx_core.volume_workspace import VolumeWorkspace

    from segresnet_mlx._types import Array


def _make_renal_inverse(shape: tuple[int, int, int]) -> tuple[SpatialInverse, tuple[int, int, int]]:
    data = np.zeros((1, *shape), dtype=np.float32)
    source_affine = np.eye(4, dtype=np.float64)
    oriented, oriented_affine = orient(data, source_affine, "LPS")
    resampled, resampled_affine = spacing(oriented, oriented_affine, (0.8, 0.8, 0.8))
    resampling = transforms.Resampling(oriented_affine, oriented.shape[1:])
    inverse = SpatialInverse(axis_codes(source_affine), resampling, resampled_affine)
    d, h, w = resampled.shape[1:]
    return inverse, (int(d), int(h), int(w))


@pytest.mark.mlx
@given(
    size=st.tuples(st.integers(1, 5), st.integers(1, 5), st.integers(1, 5)),
    pad_extra=st.tuples(st.integers(0, 4), st.integers(0, 4), st.integers(0, 4)),
    channels=st.integers(1, 3),
    sw_batch_size=st.integers(1, 2),
    overlap=st.floats(0.0, 0.5, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
@settings(max_examples=16, deadline=None)
def test_single_window_padding_and_crop_equivalence(
    size: tuple[int, int, int],
    pad_extra: tuple[int, int, int],
    channels: int,
    sw_batch_size: int,
    overlap: float,
    data: st.DataObject,
) -> None:
    """Single-window constant fast path matches general sliding_window_inference."""
    mx = import_mlx()
    roi = tuple(s + e for s, e in zip(size, pad_extra, strict=True))
    roi_size = (roi[0], roi[1], roi[2])

    host = cast(
        Float32Array,
        data.draw(
            hnp.arrays(
                np.float32,
                shape=(1, channels, *size),
                elements=st.floats(-3.0, 3.0, width=32, allow_nan=False, allow_infinity=False),
            )
        ),
    )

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
        numpy_standin,
        overlap=overlap,
        mode="constant",
        padding_mode="constant",
        predictor_input="numpy",
    )
    assert fast.shape == reference.shape
    np.testing.assert_allclose(fast, reference, rtol=0, atol=1e-6)


@given(
    shape=st.tuples(st.integers(2, 4), st.integers(2, 4), st.integers(2, 4)),
    bg_fill=st.floats(-1e5, 1e5, width=32, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
@settings(max_examples=16, deadline=None)
def test_background_skip_and_streaming_equivalence(
    shape: tuple[int, int, int],
    bg_fill: float,
    data: st.DataObject,
) -> None:
    """Channel 0 background logits do not affect postprocess_renal or postprocess_streaming."""
    inverse, resampled_shape = _make_renal_inverse(shape)
    logits = cast(
        Float32Array,
        data.draw(
            hnp.arrays(
                np.float32,
                shape=(6, *resampled_shape),
                elements=st.floats(-12.0, 12.0, width=32, allow_nan=False, allow_infinity=False),
            )
        ),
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
@pytest.mark.parametrize("fixture_name", ["segresnet_no_decoder", "segresnet_deconv"])
@pytest.mark.parametrize("corruption", [float("nan"), float("inf"), float("-inf")])
@given(
    key_index=st.integers(0, 1000),
    element_index=st.integers(0, 100_000),
)
@settings(max_examples=8, deadline=None)
def test_load_network_rejects_nonfinite_weights_property(
    fixture_name: str,
    corruption: float,
    key_index: int,
    element_index: int,
) -> None:
    """Non-finite values in any parameter tensor cause load_network to reject the file."""
    mx = import_mlx()
    spec, arrays, _ = network_fixture(fixture_name)
    names = sorted(required_shapes(spec))
    target_key = names[key_index % len(names)]
    weights = mlx_weights(arrays, mx)
    corrupted = np.array(weights[target_key], dtype=np.float32, copy=True)
    corrupted.flat[element_index % corrupted.size] = np.float32(corruption)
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
@given(data=st.data())
@settings(max_examples=12, deadline=None)
def test_run_reports_sorted_labels_present(data: st.DataObject) -> None:
    """run reports the sorted subset of bundle labels present in the exported mask."""
    mx = import_mlx()
    arrays, _ = bundle_fixture("renal")
    spec = segresnet_spec(json.loads(str(arrays["runner::spec"])))

    def dummy_predict(
        network: SegResNet,
        image: Float32Array | Array,
        config: Bundle,
        *,
        workspace: VolumeWorkspace | None = None,
    ) -> tuple[Float32Array, Runtime]:
        del network, config, workspace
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
        mask = cast(
            Float32Array,
            data.draw(
                hnp.arrays(
                    np.int64,
                    shape=ref_shape,
                    elements=st.integers(0, 5),
                )
            ).astype(np.float32),
        )

        def dummy_postprocess(_logits: Float32Array, _inverse: SpatialInverse) -> Float32Array:
            return mask

        mp.setattr(medmlx, "predict", dummy_predict)
        mp.setattr(medmlx, "postprocess_renal", dummy_postprocess)
        result = run(
            image_paths=inputs, weights_path=str(weights), output_dir=str(root / "out")
        )
        assert result["details"]["labels_present"] == sorted(int(v) for v in np.unique(mask))
