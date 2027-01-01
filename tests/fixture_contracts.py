"""Immutable reference archive schemas and typed external tensor boundaries."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, cast

import numpy as np
import torch
from medmlx_core.typing import HostArray

from segresnet_mlx._arrays import NumericArray
from segresnet_mlx._records import InfererConfig
from segresnet_mlx.topology import SegResNetSpec

if TYPE_CHECKING:
    from segresnet_mlx._types import Array

type Arrays = dict[str, HostArray]
type NumericArrays = dict[str, NumericArray]


class SpecRecord(TypedDict):
    in_channels: int
    out_channels: int
    init_filters: int
    blocks_down: list[int] | tuple[int, ...]
    blocks_up: list[int] | tuple[int, ...]
    num_groups: int
    norm_eps: float
    upsample_mode: str


class SavedFacts(TypedDict):
    dtype: str
    shape: list[int]
    qform_code: int
    sform_code: int
    affine: list[list[float]]


class Case(TypedDict):
    case: str
    saved: SavedFacts


class Metadata(TypedDict):
    schema_version: int
    reference: str
    recording_platform: str
    monai_version: str
    monai_revision: str
    model_zoo_revision: str
    reference_backend: str
    torch_threads: int
    seed: NotRequired[int]
    spec: NotRequired[SpecRecord]
    inferer: NotRequired[InfererConfig]
    kind: NotRequired[str]
    model_id: NotRequired[str]
    cases: NotRequired[list[Case]]


class Pins(TypedDict):
    fixture_schema_version: int
    monai_version: str
    monai_revision: str
    model_zoo_revision: str
    files: list[str]


class ModelMetadata(TypedDict):
    spec: SpecRecord


class PredictorMetadata(TypedDict):
    inferer: InfererConfig
    model_id: str
    kind: str
    spec: NotRequired[SpecRecord]


class BundleMetadata(TypedDict):
    cases: list[Case]


type ModelFixture = tuple[SegResNetSpec, NumericArrays, ModelMetadata]


# Torch accepts NumPy's native buffer protocol; it does not ship this annotation.
class TorchArrays(Protocol):
    def from_numpy(self, values: HostArray) -> torch.Tensor:
        """Expose a NumPy array as a Torch tensor."""
        ...


from_numpy = cast(TorchArrays, torch).from_numpy
as_numpy = cast("Callable[[Array], NumericArray]", np.array)
