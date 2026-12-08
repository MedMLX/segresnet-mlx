"""MONAI 1.6 SegResNet inference graph in MLX, using NCDHW tensors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.compensated import CompensatedFloat32Operators, CompensatedFloat48Operators
    from medmlx_core.typing import MlxRuntime

    from segresnet_mlx._types import Array

from medmlx_core.group_norm import group_norm_affine, native_group_norm_eligible
from medmlx_core.layout import require_ncdhw
from medmlx_core.nax_conv import (
    PackActivation,
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
)
from medmlx_core.ops import conv_transpose3d_ncdhw, upsample_trilinear_ncdhw
from medmlx_core.precision import Float32Operators
from medmlx_core.small_channel_conv import small_channel_conv3d, small_channel_conv3d_eligible

from segresnet_mlx.topology import Precision, SegResNetSpec


class SegResNet:
    """Raw-logit forward pass for MONAI's 3-D, group-normalized SegResNet.

    Tensors are channels-first ``(N, C, D, H, W)``; the supported inference
    contract uses float32 inputs and returned logits. This class checks rank,
    channel count and spatial divisibility but does not itself check input dtype
    or finiteness; the public patch and sliding-window helpers do.
    ``weights`` uses MONAI's state-dict keys and Torch parameter layouts
    (convolution weights are ``(out, in, kD, kH, kW)``); ``required_shapes`` in
    ``segresnet_mlx.weights`` lists them. Inference only: dropout is omitted and
    no activation is applied to the output.

    ``precision`` selects the accumulation scheme (see the README):
    ``"source-fp32"`` (default), ``"fast-fp32"``, ``"fast-fp16"``,
    ``"compensated-fp32"``, or ``"compensated-fp48"``, which needs
    ``upsample_mode="deconv"`` and raises ``ValueError`` otherwise. The first
    four return float32 layer boundaries; ``compensated-fp48`` carries paired
    float32 values through the hidden layers.
    """

    def __init__(
        self,
        spec: SegResNetSpec,
        weights: Mapping[str, Array],
        *,
        mx: MlxRuntime,
        precision: Precision = "source-fp32",
    ) -> None:
        """Bind the topology and weights and select their arithmetic operators."""
        self.spec = spec
        self._weights = weights
        self._mx = mx
        self.precision: Precision = precision
        self._use_nax = precision in ("fast-fp32", "fast-fp16") and nax_available(mx)
        self._packed_cache = PackedWeightCache()
        self._zero_biases: dict[int, Array] = {}
        # Both convolution and normalization accumulation order affect sparse
        # released-checkpoint logits; correcting only one leaves amplified drift.
        if precision in ("source-fp32", "fast-fp32", "fast-fp16"):
            self._operators = Float32Operators(mx, spec.num_groups, spec.norm_eps)
        elif precision == "compensated-fp32":
            from medmlx_core.compensated import CompensatedFloat32Operators as AccuracyOperators

            self._operators = AccuracyOperators(mx, spec.num_groups, spec.norm_eps)
        elif precision == "compensated-fp48":
            if spec.upsample_mode != "deconv":
                raise ValueError("Paired precision requires transpose-convolution upsampling")
            from medmlx_core.compensated import CompensatedFloat48Operators as PairedOperators

            self._operators = PairedOperators(mx, spec.num_groups, spec.norm_eps)
        else:
            raise ValueError(f"Unknown SegResNet precision {precision!r}")

    def __call__(self, values: Array) -> Array:
        """Return float32 logits ``(N, out_channels, D, H, W)`` for an ``(N, C, D, H, W)`` input.

        Raises:
            ValueError: If the input is not rank 5, has the wrong channel count, or a
                spatial size is not divisible by ``2 ** len(spec.blocks_up)``.
        """
        if self.precision == "compensated-fp48":
            operators = cast("CompensatedFloat48Operators", self._operators)
            return operators.round(self.paired_forward(values))
        return self._forward(values)

    def paired_forward(self, values: Array) -> Array:
        """Run the paired-precision graph without the final rounding.

        Returns ``(2N, out_channels, D, H, W)``: the high words of the ``N`` logit
        volumes followed by their low words. Their float64 sum is the logit; the
        caller (``predict_wide_logits``) does that sum on the host.
        """
        if self.precision != "compensated-fp48":
            raise ValueError("Paired logits require compensated-fp48 precision")
        operators = cast("CompensatedFloat48Operators", self._operators)
        return self._forward(operators.pack(values))

    def _forward(self, values: Array) -> Array:
        """Run the encoder and decoder, retaining skip connections between stages."""
        require_ncdhw(values, name="SegResNet input")
        if int(values.shape[1]) != self.spec.in_channels:
            raise ValueError(
                f"SegResNet input has {values.shape[1]} channels; expected {self.spec.in_channels}"
            )

        divisor = 2 ** len(self.spec.blocks_up)
        if any(int(size) % divisor for size in values.shape[2:]):
            raise ValueError(f"SegResNet spatial sizes must be divisible by {divisor}")
        hidden = self.conv(values, "convInit.conv", padding=1)
        skips: list[Array] = []
        for stage, block_count in enumerate(self.spec.blocks_down):
            if stage > 0:
                hidden = self.conv(hidden, f"down_layers.{stage}.0.conv", padding=1, stride=2)
            block_offset = 1
            for block in range(block_count):
                hidden = self.residual(hidden, f"down_layers.{stage}.{block + block_offset}")
            skips.append(hidden)

        for stage, block_count in enumerate(self.spec.blocks_up):
            hidden = self.conv(hidden, f"up_samples.{stage}.0.conv", padding=0)
            if self.spec.upsample_mode == "deconv":
                prefix = f"up_samples.{stage}.1.deconv"
                if self.precision in ("compensated-fp32", "compensated-fp48"):
                    hidden = cast("CompensatedFloat32Operators", self._operators).conv_transpose3d(
                        hidden, self._weights[f"{prefix}.weight"], self._weights[f"{prefix}.bias"]
                    )
                else:
                    hidden = conv_transpose3d_ncdhw(
                        hidden,
                        self._weights[f"{prefix}.weight"],
                        self._weights[f"{prefix}.bias"],
                        padding=0,
                        output_padding=0,
                        stride=2,
                        mx=self._mx,
                    )
                hidden = self._add(hidden, skips[-(stage + 2)])
            else:
                hidden = upsample_trilinear_ncdhw(hidden, mx=self._mx) + skips[-(stage + 2)]
            for block in range(block_count):
                hidden = self.residual(hidden, f"up_layers.{stage}.{block}")

        hidden = self._norm(hidden, "conv_final.0")
        hidden = self._relu(hidden)
        return self.conv(hidden, "conv_final.2.conv", padding=0, bias=True)

    def _zero_bias(self, channels: int) -> Array:
        bias = self._zero_biases.get(channels)
        if bias is None:
            bias = self._mx.zeros((channels,), dtype=self._mx.float32)
            self._zero_biases[channels] = bias
        return bias

    def _nax_conv(
        self,
        values: Array,
        prefix: str,
        *,
        affine: Array,
        activation: PackActivation = "none",
        residual: Array | None = None,
        cast_output_fp32: bool = True,
    ) -> Array:
        weight = self._weights[f"{prefix}.weight"]
        bias = self._zero_bias(int(weight.shape[0]))
        if self.precision == "fast-fp16":
            x_in = values if values.dtype == self._mx.float16 else values.astype(self._mx.float16)
            packed = self._packed_cache.get(
                weight, layout="ncdhw", dtype=self._mx.float16, mx=self._mx
            )
            out = nax_conv3d(
                x_in,
                packed,
                bias,
                layout="ncdhw",
                affine=affine,
                activation=activation,
                residual=residual,
                mx=self._mx,
            )
            return out.astype(self._mx.float32) if cast_output_fp32 else out
        packed = self._packed_cache.get(weight, layout="ncdhw", mx=self._mx)
        return nax_conv3d(
            values,
            packed,
            bias,
            layout="ncdhw",
            affine=affine,
            activation=activation,
            residual=residual,
            mx=self._mx,
        )

    def residual(self, values: Array, prefix: str) -> Array:
        """Pre-activation residual block: (norm, ReLU, 3x3x3 conv) twice, plus the input."""
        if self._use_nax:
            channels = int(values.shape[1])
            spatial = (int(values.shape[2]), int(values.shape[3]), int(values.shape[4]))
            dtype_bits = 16 if self.precision == "fast-fp16" else 32
            if native_group_norm_eligible(values, self.spec.num_groups) and nax_conv3d_beneficial(
                spatial, channels, channels, fused=True, dtype_bits=dtype_bits
            ):
                values_contig = self._mx.contiguous(values)
                affine1 = group_norm_affine(
                    values_contig,
                    self._weights[f"{prefix}.norm1.weight"],
                    self._weights[f"{prefix}.norm1.bias"],
                    groups=self.spec.num_groups,
                    eps=self.spec.norm_eps,
                    mx=self._mx,
                )
                hidden = self._nax_conv(
                    values_contig,
                    f"{prefix}.conv1.conv",
                    affine=affine1,
                    activation="relu",
                    cast_output_fp32=False,
                )
                affine2 = group_norm_affine(
                    hidden,
                    self._weights[f"{prefix}.norm2.weight"],
                    self._weights[f"{prefix}.norm2.bias"],
                    groups=self.spec.num_groups,
                    eps=self.spec.norm_eps,
                    mx=self._mx,
                )
                return self._nax_conv(
                    hidden,
                    f"{prefix}.conv2.conv",
                    affine=affine2,
                    activation="relu",
                    residual=values_contig,
                    cast_output_fp32=True,
                )
        hidden = self._norm(values, f"{prefix}.norm1")
        hidden = self._relu(hidden)
        hidden = self.conv(hidden, f"{prefix}.conv1.conv", padding=1)
        hidden = self._norm(hidden, f"{prefix}.norm2")
        hidden = self._relu(hidden)
        hidden = self.conv(hidden, f"{prefix}.conv2.conv", padding=1)
        return self._add(hidden, values)

    def _relu(self, values: Array) -> Array:
        """Apply ReLU using paired arithmetic under compensated-fp48 precision."""
        # fp48 activations are paired float32 words, so ReLU must act on the pair.
        return (
            cast("CompensatedFloat48Operators", self._operators).relu(values)
            if self.precision == "compensated-fp48"
            else self._mx.maximum(values, 0.0)
        )

    def _add(self, values: Array, other: Array) -> Array:
        """Add residual or skip values using the selected precision."""
        # Residual/skip add; for fp48 it is a paired-precision add, not a plain float32 sum.
        return (
            cast("CompensatedFloat48Operators", self._operators).add(values, other)
            if self.precision == "compensated-fp48"
            else values + other
        )

    def _norm(self, values: Array, prefix: str) -> Array:
        """Apply group normalization using the weights at the given prefix."""
        return self._operators.norm(
            values, self._weights[f"{prefix}.weight"], self._weights[f"{prefix}.bias"]
        )

    def conv(
        self,
        values: Array,
        prefix: str,
        *,
        padding: int,
        stride: int = 1,
        bias: bool = False,
    ) -> Array:
        """Convolve with ``{prefix}.weight`` (plus ``{prefix}.bias`` if ``bias``)."""
        weight = self._weights[f"{prefix}.weight"]
        bias_array = self._weights.get(f"{prefix}.bias") if bias else None
        if self.precision in ("fast-fp32", "fast-fp16") and weight.ndim == 5:
            spatial = (int(values.shape[2]), int(values.shape[3]), int(values.shape[4]))
            c_in, c_out = int(weight.shape[1]), int(weight.shape[0])
            if (
                self._use_nax
                and padding == 1
                and stride == 1
                and tuple(int(n) for n in weight.shape[2:]) == (3, 3, 3)
                and nax_conv3d_beneficial(spatial, c_in, c_out, fused=False, dtype_bits=32)
            ):
                return nax_conv3d(
                    self._mx.contiguous(values),
                    self._packed_cache.get(weight, layout="ncdhw", mx=self._mx),
                    self._zero_bias(c_out) if bias_array is None else bias_array,
                    layout="ncdhw",
                    mx=self._mx,
                )
            if small_channel_conv3d_eligible(
                values,
                weight,
                layout="ncdhw",
                padding=padding,
                stride=stride,
            ):
                return small_channel_conv3d(
                    values, weight, bias_array, layout="ncdhw", mx=self._mx
                )
        return self._operators.conv(
            values,
            weight,
            bias_array,
            padding=padding,
            stride=stride,
        )
