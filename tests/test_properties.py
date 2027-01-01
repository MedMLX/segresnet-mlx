"""Property-based tests for SegResNet predictor and postprocessing invariants."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from medmlx_core.runtime import import_mlx
from medmlx_core.sliding_window import sliding_window_inference
from medmlx_core.transforms import axis_codes, orient, spacing
from medmlx_core.typing import HostArray

from segresnet_mlx import transforms
from segresnet_mlx._arrays import Float32Array
from segresnet_mlx.medmlx import (
    SpatialInverse,
    postprocess_renal,
    postprocess_streaming,
)
from segresnet_mlx.predictor import BundlePredictor, SlidingWindowConfig

if TYPE_CHECKING:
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


@pytest.mark.mlx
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
