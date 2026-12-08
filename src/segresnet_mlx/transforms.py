"""MONAI 1.6 transforms of the SegResNet renal CECT bundle on top of ``medmlx_core``.

``medmlx_core`` supplies header correction, ``Orientation``, forward ``Spacing``,
``ScaleIntensityRange`` and ``paired-fused`` Metal inverse resampling. This module
keeps the bundle's ``ConcatImages``, ``Activations(sigmoid=True)`` and
``AsDiscrete(threshold=0.5)`` rounding helpers.

Image arrays are channel-first float32 ``(C, *spatial)`` and affines are 4x4 float64
voxel-to-world matrices in mm.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from medmlx_core.geometry import to_affine_nd
from medmlx_core.metal_resample import sample_volume
from medmlx_core.transforms import resample_plan

type Float32Array = npt.NDArray[np.float32]
type Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Resampling:
    """What ``SpatialResample`` records for its inverse."""

    src_affine: Float64Array
    orig_size: tuple[int, ...]


def invert_spacing(
    data: Float32Array,
    affine: Float64Array,
    record: Resampling,
) -> tuple[Float32Array, Float64Array]:
    """``SpatialResample.inverse``: resample back to the recorded affine and size."""
    result, new_affine, _ = spatial_resample(data, affine, record.src_affine, record.orig_size)
    return result, new_affine


def spatial_resample(
    data: Float32Array,
    src_affine: Float64Array,
    dst_affine: Float64Array,
    spatial_size: Sequence[int],
) -> tuple[Float32Array, Float64Array, Resampling]:
    """``monai.transforms.spatial.functional.spatial_resample``: trilinear, border, float64."""
    rank = min(data.ndim - 1, len(src_affine) - 1, 3, len(spatial_size))
    source = to_affine_nd(rank, src_affine)
    in_size = tuple(int(size) for size in data.shape[1 : rank + 1])
    size = tuple(int(value) for value in spatial_size[:rank])
    record = Resampling(source, in_size)
    plan = resample_plan(src_affine, dst_affine, in_size, size, arithmetic="paired-fused")
    if plan is None:
        return (
            data.astype(np.float32, copy=False).copy(),
            np.array(src_affine, dtype=np.float64, copy=True),
            record,
        )
    return sample_volume(data, plan, mode="bilinear"), plan.affine, record


def concatenate(channels: Sequence[Float32Array]) -> Float32Array:
    """The renal bundle's ``ConcatImages`` (``np.concatenate`` along channels)."""
    return np.concatenate(list(channels))


def sigmoid(data: Float32Array) -> Float32Array:
    """Float32 sigmoid with a stable negative tail and source threshold rounding."""
    one = np.float32(1.0)
    result = np.empty_like(data)
    negative_tail = data < np.float32(-1.0)
    tail = np.exp(data[negative_tail])
    result[negative_tail] = tail / (one + tail)
    # Keep the original expression near zero: equivalent sigmoid formulas can
    # round to opposite sides of the bundle's >= 0.5 threshold there.
    result[~negative_tail] = one / (one + np.exp(-data[~negative_tail]))
    return result


def sigmoid_threshold_mask(data: Float32Array) -> npt.NDArray[np.bool_]:
    """Threshold float32 sigmoid at 0.5 without exponentiating distant logits."""
    sample = data.flat[::1024]
    near_sample = (sample < np.float32(0.0)) & (sample >= np.float32(-0.001))
    # Dense near-zero data costs more to index than to evaluate in one pass.
    if np.count_nonzero(near_sample) > sample.size // 4:
        return sigmoid(data) >= np.float32(0.5)
    active = data >= np.float32(0.0)
    near_negative = (data < np.float32(0.0)) & (data >= np.float32(-0.001))
    # Negative values close to zero can round to sigmoid == 0.5 in float32.
    # At or below -0.001 the result is safely below the threshold.
    active[near_negative] = sigmoid(data[near_negative]) >= np.float32(0.5)
    return active
