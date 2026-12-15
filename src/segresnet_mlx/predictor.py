"""Measured MLX window execution and NumPy full-volume raw-logit inference."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.runtime import import_mlx

from segresnet_mlx._records import BundleConfig, InfererConfig
from segresnet_mlx._runtime import apply_cache_limit

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime
    from medmlx_core.volume_workspace import VolumeWorkspace

    from segresnet_mlx._types import Array, WorkspaceOptions
    from segresnet_mlx.network import SegResNet

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.layout import require_ncdhw
from medmlx_core.typing import HostArray

from segresnet_mlx._arrays import Float32Array
from segresnet_mlx.medmlx import BUNDLES


class NonFiniteLogitsError(RuntimeError):
    """Raised when network logits contain NaN or infinite values."""


@dataclass(frozen=True, slots=True)
class SlidingWindowConfig:
    """The bundle's ``SlidingWindowInferer`` settings; other options use MONAI defaults.

    Attributes:
        roi_size: Window size in voxels, ``(D, H, W)`` of the preprocessed volume.
        sw_batch_size: Windows sent to the network per call.
        overlap: Fraction of each window shared with its neighbor, in ``[0, 1)``.
        mode: Window blending, ``"constant"`` or ``"gaussian"`` (sigma scale 0.125).
        padding_mode: How a volume smaller than ``roi_size`` is padded: ``"constant"``
            (zeros), ``"reflect"``, ``"replicate"`` or ``"circular"``.
    """

    roi_size: tuple[int, int, int]
    sw_batch_size: int = 1
    overlap: float = 0.25
    mode: str = "constant"
    padding_mode: str = "constant"

    @classmethod
    def from_bundle_config(cls, config: InfererConfig | BundleConfig) -> SlidingWindowConfig:
        """Read the staged JSON's inferer section without evaluating bundle expressions.

        ``roi_size`` is required; the other listed keys default to MONAI's
        values. Values are taken literally, so a reference such as
        ``@displayable_configs#sw_overlap`` is not resolved.
        """
        inferer = cast(InfererConfig, config.get("inferer", config))
        return cls(
            cast(tuple[int, int, int], tuple(inferer["roi_size"])),
            inferer.get("sw_batch_size", 1),
            inferer.get("overlap", 0.25),
            inferer.get("mode", "constant"),
            inferer.get("padding_mode", "constant"),
        )


# Window settings of each bundle in ``segresnet_mlx.medmlx.BUNDLES``.
BUNDLE_CONFIGS = {
    name: SlidingWindowConfig(
        bundle.roi_size, bundle.sw_batch_size, bundle.overlap, bundle.mode, bundle.padding_mode
    )
    for name, bundle in BUNDLES.items()
}


class BundlePredictor:
    """Native MLX window callback with an injected network.

    ``forward`` retains the MLX-array callback API; ``predict_logits`` exports
    host logits or opts into FP32 device slab stitching.
    """

    network_label = "SegResNet"

    def __init__(
        self,
        network: Callable[[Array], Array],
        *,
        mx: MlxRuntime | None = None,
    ) -> None:
        """Initialize the network runtime and reset peak memory tracking."""
        self.network = network
        self.mx = import_mlx() if mx is None else mx
        apply_cache_limit(self.mx)
        self.mx.reset_peak_memory()

    def __call__(self, values: HostArray | Array) -> Array:
        """Run one patch through the same validated path as ``forward``."""
        return self.forward(values)

    def forward(self, values: HostArray | Array) -> Array:
        """Run one finite float32 window and return its logits as an MLX array.

        Device inputs and logits stay in MLX; finite checks read one Boolean.
        """
        if not isinstance(values, np.ndarray):
            if values.dtype != self.mx.float32 or not bool(
                self.mx.all(self.mx.isfinite(values)).item()
            ):
                raise InvalidInputError(f"{self.network_label} input must be finite float32")
            device_input = values
        else:
            device_input = self.mx.array(self._host_input(values))
        return self._forward_validated_mlx(device_input)

    def _forward_validated_mlx(self, values: Array) -> Array:
        """Run validated float32 MLX input and check logits on device."""
        logits = self.network(values)
        finite = self.mx.all(self.mx.isfinite(logits))
        self.mx.eval(logits, finite)
        if not bool(finite.item()):
            raise NonFiniteLogitsError(f"{self.network_label} produced non-finite logits")
        return logits

    def _forward_validated_window(self, values: Float32Array) -> Float32Array:
        """Export one already-validated host patch without rescanning its input."""
        logits = self._forward_validated_mlx(self.mx.array(values))
        return cast(Float32Array, np.array(logits))

    def _host_input(self, values: HostArray | Array) -> Float32Array:
        """Admit finite float32 input as a NumPy array or raise an input error."""
        host = np.asarray(values)
        if host.dtype != np.float32 or not np.isfinite(host).all():
            raise InvalidInputError(f"{self.network_label} input must be finite float32")
        return cast(Float32Array, host)

    def predict_logits(
        self,
        values: HostArray | Array,
        configuration: SlidingWindowConfig,
        *,
        workspace: VolumeWorkspace | None = None,
        accumulation: Literal["numpy", "mlx"] = "numpy",
    ) -> Float32Array:
        """Stitch preprocessed ``(N, C, D, H, W)`` float32 data into full-volume logits.

        Returns float32 NumPy ``(N, out_channels, D, H, W)`` at the input spatial
        size. Volumes smaller than ``roi_size`` are padded and cropped back. Window
        placement and blending follow MONAI's ``SlidingWindowInferer`` via the
        shared core.

        ``accumulation='mlx'`` opts into FP32 Metal slabs and completed-slab
        export. The default uses host blending; the wide-precision API remains
        a separate float64 host route.

        Raises:
            InvalidInputError: If ``values`` is not finite float32.
            ValueError: If ``values`` is not rank 5.
            NonFiniteLogitsError: If the network produced non-finite logits.
        """
        from medmlx_core.sliding_window import sliding_window_inference

        try:
            if accumulation not in {"numpy", "mlx"}:
                raise ValueError("accumulation must be 'numpy' or 'mlx'")
            host = self._host_input(values)
            require_ncdhw(host, name="SegResNet input")
            if (
                workspace is None
                and host.shape[0] == 1
                and host.shape[1] > 0
                and configuration.mode == "constant"
                and configuration.padding_mode == "constant"
                and configuration.sw_batch_size >= 1
                and 0 <= configuration.overlap < 1
                and all(
                    roi > 0 and 0 < size <= roi
                    for size, roi in zip(host.shape[2:], configuration.roi_size, strict=True)
                )
            ):
                padding = tuple(
                    ((roi - size) // 2, (roi - size + 1) // 2)
                    for size, roi in zip(host.shape[2:], configuration.roi_size, strict=True)
                )
                if any(before or after for before, after in padding):
                    window = np.ascontiguousarray(
                        np.pad(host, ((0, 0), (0, 0), *padding), mode="constant")
                    )
                else:
                    window = host
                crop = tuple(
                    slice(before, before + size)
                    for (before, _), size in zip(padding, host.shape[2:], strict=True)
                )
                # One constant-weight window contributes its logits exactly once;
                # blending would only copy and divide the same full volume.
                return self._forward_validated_window(window)[(slice(None), slice(None), *crop)]
            if accumulation == "mlx":
                finite_flags: list[Array] = []

                def checked_network(batch: Array) -> Array:
                    output = self.network(batch)
                    flag = self.mx.all(self.mx.isfinite(output))
                    self.mx.async_eval(flag)
                    finite_flags.append(flag)
                    if len(finite_flags) >= 2 and not bool(finite_flags.pop(0).item()):
                        raise NonFiniteLogitsError(
                            f"{self.network_label} produced non-finite logits"
                        )
                    return output

                logits = sliding_window_inference(
                    values,
                    configuration.roi_size,
                    configuration.sw_batch_size,
                    checked_network,
                    overlap=configuration.overlap,
                    mode=configuration.mode,
                    padding_mode=configuration.padding_mode,
                    predictor_input="mlx",
                    # MLX reduction kernels depend on layout. Match MONAI's sliced
                    # batch-one input without a second padded volume or patch copy.
                    preserve_window_strides=True,
                    workspace=workspace,
                    accumulation="mlx",
                    overlap_prediction=True,
                    check_finite=False,
                )
                if finite_flags and not all(bool(flag.item()) for flag in finite_flags):
                    raise NonFiniteLogitsError(f"{self.network_label} produced non-finite logits")
                return logits
            return sliding_window_inference(
                host,
                configuration.roi_size,
                configuration.sw_batch_size,
                self._forward_validated_window,
                overlap=configuration.overlap,
                mode=configuration.mode,
                padding_mode=configuration.padding_mode,
                predictor_input="numpy",
                # MLX reduction kernels depend on layout. Match MONAI's sliced
                # batch-one input without a second padded volume or patch copy.
                preserve_window_strides=True,
                workspace=workspace,
            )
        finally:
            self.mx.clear_cache()


def predict_logits(
    values: HostArray | Array,
    configuration: SlidingWindowConfig,
    *,
    network: Callable[[Array], Array],
    accumulation: Literal["numpy", "mlx"] = "numpy",
) -> Float32Array:
    """Return float32 NumPy NCDHW logits on the preprocessed grid.

    ``values`` is preprocessed, finite float32 ``(N, C, D, H, W)``; the result has the
    same spatial size. Input preparation, activation, label mapping, image I/O and QC
    are external. ``accumulation='mlx'`` opts into FP32 Metal slab blending and
    requires a shared core with that accumulation option.
    """
    return BundlePredictor(network).predict_logits(
        values, configuration, accumulation=accumulation
    )


def predict_wide_logits(
    network: SegResNet,
    values: Float32Array,
    configuration: SlidingWindowConfig,
    *,
    mx: MlxRuntime,
    workspace: VolumeWorkspace | None = None,
) -> Float32Array:
    """Carry paired Metal logits into FP64 host blending, rounding only at export.

    Preprocessed values and checkpoint parameters remain the same FP32 inputs.
    The original MONAI float64 network/inferer is the independent oracle for this
    explicit precision. The learned graph runs on Metal; host work is stitching.
    """
    from medmlx_core.sliding_window import sliding_window_inference

    mx.reset_peak_memory()

    def window(
        patch: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Combine paired Metal output words into float64 host logits."""
        result = network.paired_forward(mx.array(patch.astype(np.float32)))
        mx.eval(result)
        packed = np.array(result, dtype=np.float32)
        batch = packed.shape[0] // 2
        output = packed[:batch].astype(np.float64) + packed[batch:].astype(np.float64)
        if not np.isfinite(output).all():
            raise NonFiniteLogitsError("SegResNet produced non-finite paired logits")
        del result
        return output

    workspace_options: WorkspaceOptions = {} if workspace is None else {"workspace": workspace}
    try:
        logits = sliding_window_inference(
            values.astype(np.float64),
            configuration.roi_size,
            configuration.sw_batch_size,
            window,
            overlap=configuration.overlap,
            mode=configuration.mode,
            padding_mode=configuration.padding_mode,
            predictor_input="numpy",
            **workspace_options,
        )
        return logits.astype(np.float32) if workspace is None else workspace.float32(logits)
    finally:
        # Reuse same-shaped Metal allocations across windows, including when
        # paired arithmetic requires a wider host accumulator.
        mx.clear_cache()
