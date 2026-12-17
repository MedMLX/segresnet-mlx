"""medmlx declaration and runner for the MONAI SegResNet renal CECT bundle."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from segresnet_mlx._arrays import Float32Array, Float64Array
from segresnet_mlx._records import RunResult, Runtime

if TYPE_CHECKING:
    from medmlx_core.volume_workspace import VolumeWorkspace

    from segresnet_mlx._types import Array
    from segresnet_mlx.network import SegResNet

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.errors import (
    InvalidInputError,
    ModelExecutionError,
)
from medmlx_core.files import PathLike, input_channels, output_targets, publish
from medmlx_core.geometry import affine_to_spacing
from medmlx_core.outputs import artifact
from medmlx_core.runtime import import_mlx
from medmlx_core.transforms import (
    axis_codes,
    orient,
    scale_intensity_range,
    spacing,
)
from medmlx_core.volumes import read_monai_volume, write_volume
from medmlx_core.weights import weights_file, weights_revision

from segresnet_mlx import transforms
from segresnet_mlx.topology import Precision, SegResNetSpec


@dataclass(frozen=True, slots=True)
class Bundle:
    """One MONAI bundle: network topology, inferer settings and file contract.

    ``roi_size``, ``sw_batch_size``, ``overlap``, ``mode`` and ``padding_mode`` are the
    sliding-window settings described in ``SlidingWindowConfig``. ``channels`` names the
    ``image_paths`` keys the bundle needs, in network channel order. ``labels`` maps
    each value written to the mask to its name; ``output_dtype`` is the NIfTI dtype.
    """

    spec: SegResNetSpec
    roi_size: tuple[int, int, int]
    sw_batch_size: int
    overlap: float
    channels: tuple[str, ...]
    labels: Mapping[int, str]
    output_dtype: type[np.float32]
    mode: str = "constant"
    padding_mode: str = "constant"


# The renal bundle uses the MONAI SegResNet defaults for blocks_down (1, 2, 2, 4),
# blocks_up (1, 1, 1), group norm with 8 groups and eps 1e-5, with deconv upsampling.
RENAL = "renalStructures_CECT_segmentation"
BUNDLES: dict[str, Bundle] = {
    RENAL: Bundle(
        spec=SegResNetSpec(3, 6, 32, upsample_mode="deconv"),
        roi_size=(96, 96, 96),
        sw_batch_size=4,
        overlap=0.25,
        channels=("arterial", "venous", "excretory"),
        labels={
            0: "background",
            1: "artery",
            2: "vein",
            3: "ureter",
            4: "neoplasm",
            5: "parenchyma",
        },
        output_dtype=np.float32,
    ),
}

RENAL_CECT_MODEL: ModelDeclaration = {
    "id": "segresnet-renal-cect",
    "label": "SegResNet renal CECT",
    "task": "segmentation",
    "input_requirements": [{
        "images": {
            f"image_paths.{phase}": {
                "modality": "CT", "contrast": "enhanced", "phase": phase, "units": "HU",
            }
            for phase in BUNDLES[RENAL].channels
        },
        "same_grid": True,
    }],
    "run": "segresnet_mlx.medmlx:run",
    "validate_arguments": "segresnet_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "segresnet_mlx.medmlx:estimate_peak_bytes",
    "cohort": "segresnet_mlx.medmlx:load_model",
    # Measured MLX peak for a 270x160x63 three-phase CT crop; larger inputs need more.
    "peak_memory_gb": 2.8,
    "summary": "Renal structures from arterial, venous and excretory phase CT.",
    "labels": {
        str(value): name
        for value, name in BUNDLES[RENAL].labels.items()
    },
    "example_arguments": {
        "image_paths": {
            "arterial": "arterial.nii.gz",
            "venous": "venous.nii.gz",
            "excretory": "excretory.nii.gz",
        },
        "output_dir": "segresnet_out",
    },
}

MODEL_ID = "segresnet-renal-cect"
WEIGHTS_NAME = "segresnet-renal-cect.safetensors"
OUTPUT_NAME = "mask.nii.gz"

# The renal bundle's Spacingd pixdim, in mm.
_RENAL_SPACING = (0.8, 0.8, 0.8)


@dataclass(frozen=True, slots=True)
class Volume:
    """A finite 3D NIfTI input and its float32 voxels on the reader-selected grid.

    ``data`` has no channel axis and keeps the file's voxel axis order; ``affine`` is
    the voxel-to-world matrix chosen by the nibabel reader after MONAI's header
    correction (see ``load_volume``), and ``shape`` is the stored shape.
    """

    path: Path
    shape: tuple[int, int, int]
    affine: Float64Array
    data: Float32Array


@dataclass(frozen=True, slots=True)
class SpatialInverse:
    """The reference key's applied transforms, which the bundle's ``Invertd`` reverses.

    ``affine`` is the voxel-to-world matrix of the preprocessed grid that the network
    sees (after reorientation and resampling). ``orientation`` holds the axis codes
    of the source affine, which ``Orientation.inverse`` reorients back to.
    """

    orientation: str
    resampling: transforms.Resampling
    affine: Float64Array


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Project the three aligned renal phases onto the model's 0.8 mm grid."""
    if len(images) != 3 or arguments.get("weights_path") is not None:
        return None
    shape, spacing = images[0]["shape"], images[0]["spacing_mm"]
    if len(shape) != 3 or not spacing or len(spacing) != 3:
        return None
    extent = [n * mm for n, mm in zip(shape, spacing, strict=True)]
    if not all(math.isfinite(x) and 0 < x < 2**31 for x in extent):
        return None
    # Bound the full field of view before foreground cropping. The default dense
    # path retains six logits and a normalizer alongside the three input phases.
    voxels = math.prod(math.ceil(x / mm) for x, mm in zip(extent, _RENAL_SPACING, strict=True))
    channels = 3 if arguments.get("streaming") else 3 + 6 + 1
    return 2_800_000_000 + 4 * channels * max(0, voxels - 270 * 160 * 63)


def validate_arguments(*, precision: Precision, streaming: object, **_: object) -> None:
    """Validate inference options before opening the three contrast phases."""
    _check_precision(precision)
    if type(streaming) is not bool:
        raise InvalidInputError("streaming must be true or false")


def run(
    *,
    image_paths: Mapping[str, PathLike],
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    overwrite: bool = False,
    precision: Precision = "source-fp32",
    streaming: bool = False,
    scratch_dir: PathLike | None = None,
) -> RunResult:
    """Segment renal structures from co-registered arterial, venous and excretory CT.

    ``image_paths`` maps ``arterial``, ``venous`` and ``excretory`` to finite 3D
    NIfTI volumes with identical shape and affine (atol 1e-5); the bundle's
    ``renalStructures_CECT_segmentation`` preprocessing, sliding window and
    inverse transforms run unchanged. Writes ``mask.nii.gz`` in ``output_dir`` on
    the arterial shape and reader-selected affine (see ``Volume``): float32 labels
    0-5, as the bundle's ``SaveImaged`` wrote them. Every argument and output target
    is checked before weights download or inputs load. Meter and micron headers
    are converted to mm and an unspecified unit is taken as mm. Paths are not
    locked against concurrent replacement after the alias check. To segment several
    studies with one loaded network, use :func:`load_model`.

    ``precision="compensated-fp32"`` uses Metal float pairs for convolution and
    GroupNorm accumulation, with float32 layer boundaries. Its source comparison
    uses float64 internal accumulators and float32 outputs. The default retains the
    Torch-order FP32 arithmetic. ``compensated-fp48`` carries both words through the
    hidden layers and uses float64 host stitching before one float32 logits export.
    It compares with the unchanged original graph evaluated in float64 throughout
    its network and inferer.

    Args:
        image_paths: ``{"arterial": ..., "venous": ..., "excretory": ...}`` CT NIfTI
            files on one voxel grid.
        output_dir: Directory for ``mask.nii.gz``; created if missing.
        weights_path: Folder containing ``segresnet-renal-cect.safetensors`` as
            published in ``MedMLX/segresnet-renal-cect-mlx``; ``None`` downloads it
            into the shared MedMLX cache. Hub-cache symlinks keep their file name.
        overwrite: Replace an existing ``mask.nii.gz`` when true; defaults to false.
        precision: ``source-fp32`` (default), ``fast-fp32``, ``fast-fp16``,
            ``compensated-fp32`` or ``compensated-fp48``.
        streaming: Use bounded blending intermediates and temporary mapped logits.
            The final label volume remains resident; defaults to False.
        scratch_dir: Existing parent folder for temporary maps when streaming is
            enabled; None uses the system temporary directory. Files are removed on
            exit.

    Returns:
        ``{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}``.
        The ``mask`` artifact is a ``label_map`` in ``image_physical`` space on the
        arterial grid, listing the bundle's labels 0-5. ``details`` is described by
        ``segresnet_mlx._records.Details`` and always has ``requires_human_review``
        set to true.

    Raises:
        InvalidInputError: Unknown precision, wrong or absent ``image_paths`` channels,
            ``overwrite`` or ``streaming`` not a bool, an output target that exists
            without ``overwrite`` or aliases an input, or an unreadable, non-3D,
            non-finite, unknown-unit or mismatched-grid NIfTI input.
        AssetNotReadyError: The weights folder or file is missing, or the file does
            not match the bundle's network.
        ModelExecutionError: Inference failed or produced a mask off the source grid
            or with labels outside the bundle's set.
    """
    config = BUNDLES[RENAL]
    sources, mask_path = _check_arguments(
        config,
        image_paths,
        output_dir,
        overwrite=overwrite,
        precision=precision,
        streaming=streaming,
        scratch_dir=scratch_dir,
    )
    weights = weights_file(MODEL_ID, weights_path, WEIGHTS_NAME)
    started = time.perf_counter()
    volumes = load_inputs(list(sources.items()))
    from segresnet_mlx.weights import load_network

    network = load_network(weights, spec=config.spec, precision=precision)
    return _segment(
        network, config, volumes, mask_path, precision=precision, streaming=streaming,
        scratch_dir=scratch_dir, revision=weights_revision(weights.parent), started=started,
    )


class SegResNetModel:
    """One loaded renal SegResNet reused for serial three-phase CTs until :meth:`close`.

    Weight admission and network construction happen once, for one ``precision``;
    each :meth:`run` call then has the one-shot :func:`run` contract for one study.
    The model owns only the network: volumes, logits and masks belong to each call,
    and MLX's buffer cache is cleared after each call. ``weights_revision`` is read
    at loading, and each call's ``load_inputs_and_weights`` covers reading the
    phases only.
    """

    def __init__(
        self, *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
    ) -> None:
        """Admit and load the checkpoint, raising like :func:`run`."""
        _check_precision(precision)
        self._mx = import_mlx()
        weights = weights_file(MODEL_ID, weights_path, WEIGHTS_NAME)
        from segresnet_mlx.weights import load_network

        self._precision: Precision = precision
        self._revision = weights_revision(weights.parent)
        self._network: SegResNet | None = load_network(
            weights, spec=BUNDLES[RENAL].spec, precision=precision
        )

    def run(
        self,
        *,
        image_paths: Mapping[str, PathLike],
        output_dir: PathLike,
        overwrite: bool = False,
        streaming: bool = False,
        scratch_dir: PathLike | None = None,
    ) -> RunResult:
        """Segment one three-phase study with the loaded network; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        network = self._network
        if network is None:
            raise RuntimeError("SegResNet model is closed")
        config = BUNDLES[RENAL]
        sources, mask_path = _check_arguments(
            config,
            image_paths,
            output_dir,
            overwrite=overwrite,
            precision=self._precision,
            streaming=streaming,
            scratch_dir=scratch_dir,
        )
        started = time.perf_counter()
        try:
            volumes = load_inputs(list(sources.items()))
            return _segment(
                network, config, volumes, mask_path, precision=self._precision,
                streaming=streaming, scratch_dir=scratch_dir, revision=self._revision,
                started=started,
            )
        finally:
            # Return this case's freed buffers so the next case starts from the
            # resident weights alone, as a one-shot run in a new process would.
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the network; later :meth:`run` calls raise ``RuntimeError``."""
        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> SegResNetModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
) -> SegResNetModel:
    """Load the renal SegResNet once to segment several studies, or for a MedMLX cohort.

    ``weights_path`` and ``precision`` have their meaning in :func:`run`. Close the
    returned model, or use it as a context manager, to release it.
    """
    return SegResNetModel(weights_path=weights_path, precision=precision)


def _segment(
    network: SegResNet,
    config: Bundle,
    volumes: list[Volume],
    mask_path: Path,
    *,
    precision: Precision,
    streaming: bool,
    scratch_dir: PathLike | None,
    revision: str | None,
    started: float,
) -> RunResult:
    """Preprocess, predict, restore and publish one study read by :func:`load_inputs`."""
    reference_shape = volumes[0].shape
    reference_affine = volumes[0].affine
    loaded = time.perf_counter()
    image, inverse = preprocess_renal(volumes)
    # The one-shot and resident callers also hold this private list. Drop the
    # phase arrays here, before allocating inference buffers.
    volumes.clear()
    network_shape = list(image.shape[2:])
    prepared = time.perf_counter()
    # Transfer ownership before inference. Retaining both copies of a three-phase
    # volume through all windows can cost more than a GiB on the resampled grid.
    inputs: Float32Array | Array
    if network.precision == "compensated-fp48":
        inputs = image
    else:
        try:
            inputs = import_mlx().array(np.ascontiguousarray(image))
        except (RuntimeError, ValueError) as error:
            raise ModelExecutionError(f"SegResNet MLX inference failed: {error}") from error
    del image
    if streaming:
        from medmlx_core.volume_workspace import VolumeWorkspace

        context = VolumeWorkspace(Path(scratch_dir).expanduser() if scratch_dir else None)
    else:
        context = nullcontext(None)
    with context as workspace:
        logits, runtime = predict(network, inputs, config, workspace=workspace)
        del inputs
        predicted = time.perf_counter()
        mask = (
            postprocess_renal(logits[0], inverse)
            if workspace is None
            else postprocess_streaming(logits[0], inverse)
        )
    present = [
        int(label)
        for label in np.flatnonzero(
            np.bincount(mask.astype(np.uint8).ravel(), minlength=len(config.labels))
        )
    ]
    dtype = config.output_dtype
    publish({mask_path: lambda path: write_volume(path, mask, reference_affine, dtype=dtype)})
    finished = time.perf_counter()
    return {
        "outputs": {"mask": mask_path.as_posix()},
        "artifacts": {
            "mask": artifact(
                kind="label_map",
                coordinate_space="image_physical",
                grid_of=f"image_paths.{config.channels[0]}",
                labels=[{"value": value, "name": name} for value, name in config.labels.items()],
            )
        },
        "details": {
            "weights_revision": revision,
            "bundle": RENAL,
            "precision": precision,
            "streaming": streaming,
            "labels": {str(value): name for value, name in config.labels.items()},
            "labels_present": present,
            "input_shape": list(reference_shape),
            "network_input_shape": network_shape,
            "output_dtype": np.dtype(config.output_dtype).name,
            "sliding_window": {
                "roi_size": list(config.roi_size),
                "sw_batch_size": config.sw_batch_size,
                "overlap": config.overlap,
                "mode": config.mode,
                "padding_mode": config.padding_mode,
            },
            "mlx_device": runtime["device"],
            "peak_mlx_bytes": runtime["peak_bytes"],
            "seconds": {
                "load_inputs_and_weights": round(loaded - started, 4),
                "preprocess": round(prepared - loaded, 4),
                "inference": round(predicted - prepared, 4),
                "postprocess_and_write": round(finished - predicted, 4),
            },
            "requires_human_review": True,
        },
    }


def _check_arguments(
    config: Bundle,
    image_paths: Mapping[str, PathLike],
    output_dir: PathLike,
    *,
    overwrite: bool,
    precision: Precision,
    streaming: bool,
    scratch_dir: PathLike | None,
) -> tuple[dict[str, Path], Path]:
    """Check every ``run`` argument before weights, inputs or MLX are loaded.

    Returns the input files by channel, in network order, and the mask path.
    """
    _check_precision(precision)
    sources = input_channels(image_paths, config.channels)
    if not isinstance(cast(object, streaming), bool):
        raise InvalidInputError("streaming must be true or false")
    if streaming and scratch_dir is not None and not Path(scratch_dir).expanduser().is_dir():
        raise InvalidInputError("scratch_dir must name an existing directory")
    targets = output_targets(
        output_dir, {"mask": OUTPUT_NAME}, overwrite=overwrite, inputs=sources.values()
    )
    return sources, targets["mask"]


def _check_precision(precision: Precision) -> None:
    """Reject a precision the renal SegResNet does not implement."""
    if precision not in {
        "source-fp32",
        "fast-fp32",
        "fast-fp16",
        "compensated-fp32",
        "compensated-fp48",
    }:
        raise InvalidInputError(f"Unknown SegResNet precision {precision!r}")


def preprocess_renal(volumes: list[Volume]) -> tuple[Float32Array, SpatialInverse]:
    """The renal bundle's ``preprocessing`` from ``EnsureChannelFirstd`` onward.

    Each phase is reoriented to LPS and resampled to 0.8 mm. A later phase reuses
    the first phase's output shape when its oriented grid matches (as ``Spacingd``
    does across keys). Each phase is scaled from [-1000, 1000] HU to [0, 1]
    and clipped before the channels are concatenated. Returns the
    ``(1, 3, *spatial)`` float32 network input, with spatial axes in (L, P, S)
    order, and the arterial key's inverse record.
    """
    channels: Float32Array | None = None
    record: SpatialInverse | None = None
    first_shape: tuple[int, ...] | None = None
    first_pixdim: Float64Array | None = None
    output_shape: tuple[int, ...] | None = None
    for index, volume in enumerate(volumes):
        oriented, affine = orient(volume.data[None], volume.affine, "LPS")
        pixdim = affine_to_spacing(affine, 3)
        if first_shape is None or first_pixdim is None:
            first_shape, first_pixdim = oriented.shape[1:], pixdim
            should_match = False
        else:
            should_match = first_shape == oriented.shape[1:] and np.allclose(
                first_pixdim, pixdim, atol=1e-3
            )
        resampled, resampled_affine = spacing(
            oriented,
            affine,
            _RENAL_SPACING,
            spatial_size=output_shape if should_match else None,
            backend="metal",
        )
        if channels is None:
            output_shape = resampled.shape[1:]
            channels = np.empty((len(volumes), *output_shape), dtype=np.float32)
        elif resampled.shape[1:] != output_shape:
            raise ValueError("Renal phases must share a resampled grid")
        if record is None:
            resampling = transforms.Resampling(affine, oriented.shape[1:])
            record = SpatialInverse(axis_codes(volume.affine), resampling, resampled_affine)
        # Fill the final tensor one phase at a time to avoid a full concatenation.
        channels[index] = scale_intensity_range(resampled[0], -1000, 1000, 0.0, 1.0)
        del resampled, oriented
    if record is None or channels is None:
        raise ValueError("preprocess_renal requires at least one volume")
    return channels[None], record


def _check_renal_logits(logits: Float32Array, caller: str) -> None:
    """Require channel-first 4D logits with background plus at least one foreground class."""
    if logits.ndim != 4 or logits.shape[0] <= 1:
        raise ValueError(f"{caller} requires (C, D, H, W) logits with C >= 2; got {logits.shape}")


def _invert_and_threshold(
    logits: Float32Array, inverse: SpatialInverse
) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]]:
    """Invert spatial resampling and orientation on foreground logits, then threshold sigmoid."""
    values, affine = transforms.invert_spacing(logits, inverse.affine, inverse.resampling)
    values, _ = orient(values, affine, inverse.orientation)
    # Preserve float32 sigmoid rounding at the threshold, including near-negative logits.
    return transforms.sigmoid_threshold_mask(values)


def postprocess_renal(logits: Float32Array, inverse: SpatialInverse) -> Float32Array:
    """``Invertd`` (0.8 mm grid back to the source grid), sigmoid, 0.5, ``MergeClassesd``.

    ``logits`` is ``(6, *spatial)`` on the resampled grid. Returns the float32 label
    map (values 0-5) on the source grid. The inversion is applied to the logits
    before the sigmoid, in the bundle's order.
    """
    _check_renal_logits(logits, "postprocess_renal")
    # Background never contributes to the final class map.
    active = _invert_and_threshold(logits[1:], inverse)
    # Foreground channels correspond to class IDs 1..K; the first active one wins.
    labels = np.zeros(active.shape[1:], dtype=np.float32)
    for channel in range(active.shape[0], 0, -1):
        np.copyto(labels, np.float32(channel), where=active[channel - 1])
    return labels


def postprocess_streaming(logits: Float32Array, inverse: SpatialInverse) -> Float32Array:
    """``postprocess_renal`` one class channel at a time, bounding class storage.

    Each foreground channel is inverted, thresholded and merged in turn; a voxel keeps
    the first channel that claims it, as ``MergeClassesd`` does.
    """
    _check_renal_logits(logits, "postprocess_streaming")
    first = _invert_and_threshold(logits[1:2], inverse)[0]
    labels = np.zeros(first.shape, dtype=np.float32)
    np.copyto(labels, np.float32(1), where=first)
    for channel in range(2, logits.shape[0]):
        active = _invert_and_threshold(logits[channel : channel + 1], inverse)[0]
        labels[(labels == 0) & active] = channel
    return labels


def load_inputs(roles: list[tuple[str, str | Path | None]]) -> list[Volume]:
    """Load each ``(role, path)`` and require one shared voxel grid.

    Every volume must match the first one's shape and affine (``atol=1e-5``).
    This check does not align mismatched inputs; bundle preprocessing may still
    resample the admitted grid afterward.
    """
    # Decompress the three phases independently. Ordered results preserve
    # the reference grid and which invalid phase is reported first.
    def read_phase(item: tuple[str, str | Path | None]) -> Volume:
        role, path = item
        return load_volume(Path(str(path)).expanduser().resolve(), role)

    with ThreadPoolExecutor(max_workers=3) as pool:
        volumes = list(pool.map(read_phase, roles))
    reference = volumes[0]
    for (role, _), volume in zip(roles[1:], volumes[1:], strict=True):
        if volume.shape != reference.shape or not np.allclose(
            volume.affine, reference.affine, atol=1e-5, rtol=0
        ):
            raise InvalidInputError(
                f"{role} must share {roles[0][0]}'s voxel grid (shape and affine); "
                "resample it explicitly first"
            )
    return volumes


def load_volume(path: Path, role: str) -> Volume:
    """MONAI's nibabel ``LoadImage`` via ``medmlx_core.volumes.read_monai_volume``."""
    volume = read_monai_volume(path, role=role)
    depth, height, width = volume.data.shape
    return Volume(path=path, shape=(depth, height, width), affine=volume.affine, data=volume.data)


def predict(
    network: SegResNet,
    image: Float32Array | Array,
    config: Bundle,
    *,
    workspace: VolumeWorkspace | None = None,
) -> tuple[Float32Array, Runtime]:
    """Run the bundle's ``SlidingWindowInferer`` settings around the MLX network.

    ``image`` is the preprocessed ``(1, C, *spatial)`` array. Returns float32 logits
    ``(1, out_channels, *spatial)`` and the MLX device and peak memory in bytes.
    Raises ``ModelExecutionError`` if inference fails.
    """
    from segresnet_mlx.predictor import BundlePredictor, SlidingWindowConfig, predict_wide_logits

    mx = import_mlx()
    window = SlidingWindowConfig(
        config.roi_size, config.sw_batch_size, config.overlap, config.mode, config.padding_mode
    )
    try:
        if network.precision == "compensated-fp48":
            host = np.ascontiguousarray(image, dtype=np.float32)
            logits = predict_wide_logits(network, host, window, mx=mx, workspace=workspace)
        else:
            if isinstance(image, np.ndarray):
                image = np.ascontiguousarray(image, dtype=np.float32)
            logits = BundlePredictor(network, mx=mx).predict_logits(
                image, window, workspace=workspace, accumulation="mlx"
            )
    except (RuntimeError, ValueError) as error:
        raise ModelExecutionError(f"SegResNet MLX inference failed: {error}") from error
    return logits, {"device": str(mx.default_device()), "peak_bytes": mx.get_peak_memory()}


__all__ = ["BUNDLES", "OUTPUT_NAME", "RENAL_CECT_MODEL", "SegResNetModel", "load_model", "run"]
