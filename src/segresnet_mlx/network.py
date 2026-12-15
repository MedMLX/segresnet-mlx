"""MONAI 1.6 SegResNet inference graph in MLX, using NCDHW tensors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from medmlx_core.compensated import CompensatedFloat32Operators, CompensatedFloat48Operators
    from medmlx_core.typing import MlxRuntime

    from segresnet_mlx._types import Array

from medmlx_core.group_norm import group_norm_affine, native_group_norm, native_group_norm_eligible
from medmlx_core.layout import require_ncdhw
from medmlx_core.nax_conv import (
    PackActivation,
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
)
from medmlx_core.ops import conv3d_ncdhw, conv_transpose3d_ncdhw, upsample_trilinear_ncdhw
from medmlx_core.precision import Float32Operators
from medmlx_core.small_channel_conv import small_channel_conv3d, small_channel_conv3d_eligible

from segresnet_mlx._direct_conv import direct_conv, direct_conv_eligible
from segresnet_mlx.topology import Precision, SegResNetSpec

# Spatial edge from which each block is evaluated before the next is built.
_BARRIER_EDGE = 48
# Spatial edge from which a residual block evaluates its convolutions separately.
_STAGED_EDGE = 96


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
        self._is_fast = precision in ("fast-fp32", "fast-fp16")
        self._fast_fp16 = precision == "fast-fp16"
        self._use_nax = self._is_fast and nax_available(mx)
        self._packed_cache = PackedWeightCache()
        self._fp16_weights: dict[str, Array] = {}
        self._1x1_weights: dict[tuple[str, bool], Array] = {}
        self._direct_weights: dict[tuple[str, bool], Array] = {}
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
        # Each block at the two largest resolutions is evaluated before the next is
        # built: one lazy graph for the whole forward pass keeps every block's
        # temporaries alive together. The operations are unchanged, so the logits
        # are too. The FP16 tier keeps one graph: its peak is the lowest already,
        # and the barriers slow it.
        def evaluate(value: Array) -> None:
            if not self._fast_fp16 and int(value.shape[2]) >= _BARRIER_EDGE:
                self._mx.eval(value)

        hidden = self.conv(values, "convInit.conv", padding=1)
        evaluate(hidden)
        skips: list[Array] = []
        num_up = len(self.spec.blocks_up)
        for stage, block_count in enumerate(self.spec.blocks_down):
            if stage > 0:
                hidden = self.conv(hidden, f"down_layers.{stage}.0.conv", padding=1, stride=2)
            for block in range(block_count):
                hidden = self.residual(hidden, f"down_layers.{stage}.{block + 1}")
                evaluate(hidden)
            if stage < num_up:
                skips.append(hidden)

        for stage, block_count in enumerate(self.spec.blocks_up):
            hidden = self.conv(hidden, f"up_samples.{stage}.0.conv", padding=0)
            if self.spec.upsample_mode == "deconv":
                hidden = self._deconv(hidden, f"up_samples.{stage}.1.deconv")
            else:
                hidden = upsample_trilinear_ncdhw(hidden, mx=self._mx)
                if self._fast_fp16 and hidden.dtype != self._mx.float16:
                    hidden = hidden.astype(self._mx.float16)
            hidden = self._add(hidden, skips.pop())
            evaluate(hidden)
            for block in range(block_count):
                hidden = self.residual(hidden, f"up_layers.{stage}.{block}")
                evaluate(hidden)

        hidden = self._norm_relu(hidden, "conv_final.0")
        if hidden.dtype != self._mx.float32:
            hidden = hidden.astype(self._mx.float32)
        return self.conv(hidden, "conv_final.2.conv", padding=0, bias=True, fp16=False)

    def _as_fp16(self, values: Array) -> Array:
        return values if values.dtype == self._mx.float16 else values.astype(self._mx.float16)

    def _weight(self, key: str, *, fp16: bool = False) -> Array:
        if not fp16:
            return self._weights[key]
        cached = self._fp16_weights.get(key)
        if cached is None:
            source = self._weights[key]
            cached = source if source.dtype == self._mx.float16 else source.astype(self._mx.float16)
            self._fp16_weights[key] = cached
        return cached

    def _weight_1x1(self, key: str, out_channels: int, in_channels: int, *, fp16: bool) -> Array:
        cache_key = (key, fp16)
        cached = self._1x1_weights.get(cache_key)
        if cached is None:
            cached = self._mx.reshape(self._weight(key, fp16=fp16), (out_channels, in_channels))
            self._1x1_weights[cache_key] = cached
        return cached

    def _deconv(self, values: Array, prefix: str) -> Array:
        if self.precision in ("compensated-fp32", "compensated-fp48"):
            return cast("CompensatedFloat32Operators", self._operators).conv_transpose3d(
                values, self._weights[f"{prefix}.weight"], self._weights[f"{prefix}.bias"]
            )
        fp16 = self._fast_fp16
        x_in = self._as_fp16(values) if fp16 else values
        return conv_transpose3d_ncdhw(
            x_in,
            self._weight(f"{prefix}.weight", fp16=fp16),
            self._weight(f"{prefix}.bias", fp16=fp16),
            padding=0,
            output_padding=0,
            stride=2,
            mx=self._mx,
        )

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
    ) -> Array:
        weight = self._weights[f"{prefix}.weight"]
        bias = self._zero_bias(int(weight.shape[0]))
        if self._fast_fp16:
            x_in = self._as_fp16(values)
            packed = self._packed_cache.get(
                weight, layout="ncdhw", dtype=self._mx.float16, mx=self._mx
            )
            return nax_conv3d(
                x_in,
                packed,
                bias,
                layout="ncdhw",
                affine=affine,
                activation=activation,
                residual=residual,
                mx=self._mx,
            )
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
            x_in = self._as_fp16(values) if self._fast_fp16 else values
            channels = int(x_in.shape[1])
            spatial = (int(x_in.shape[2]), int(x_in.shape[3]), int(x_in.shape[4]))
            dtype_bits = 16 if self._fast_fp16 else 32
            if native_group_norm_eligible(x_in, self.spec.num_groups) and nax_conv3d_beneficial(
                spatial, channels, channels, fused=True, dtype_bits=dtype_bits
            ):
                values_contig = self._mx.contiguous(x_in)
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
                )
        hidden = self._norm_relu(values, f"{prefix}.norm1")
        hidden = self.conv(hidden, f"{prefix}.conv1.conv", padding=1)
        if not self._fast_fp16 and int(values.shape[2]) >= _STAGED_EDGE:
            # A full-resolution block evaluates its first convolution before building
            # the second, so their workspaces are not live together.
            self._mx.eval(hidden)
        hidden = self._norm_relu(hidden, f"{prefix}.norm2")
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

    def _norm_relu(self, values: Array, prefix: str) -> Array:
        """Apply group normalization using the weights at the given prefix."""
        weight = self._weights[f"{prefix}.weight"]
        bias = self._weights[f"{prefix}.bias"]
        if self._is_fast and native_group_norm_eligible(values, self.spec.num_groups):
            normalized = native_group_norm(
                values,
                weight,
                bias,
                groups=self.spec.num_groups,
                eps=self.spec.norm_eps,
                silu=False,
                mx=self._mx,
            )
            return self._relu(normalized)
        x_in = values if values.dtype == self._mx.float32 else values.astype(self._mx.float32)
        if isinstance(self._operators, Float32Operators):
            return self._operators.norm(x_in, weight, bias, relu=True)
        return self._relu(self._operators.norm(x_in, weight, bias))

    def conv(
        self,
        values: Array,
        prefix: str,
        *,
        padding: int,
        stride: int = 1,
        bias: bool = False,
        fp16: bool | None = None,
    ) -> Array:
        """Convolve with ``{prefix}.weight`` (plus ``{prefix}.bias`` if ``bias``)."""
        weight_key = f"{prefix}.weight"
        bias_key = f"{prefix}.bias"
        weight = self._weights[weight_key]
        bias_array = self._weights.get(bias_key) if bias else None
        if self._is_fast and weight.ndim == 5:
            spatial = (int(values.shape[2]), int(values.shape[3]), int(values.shape[4]))
            c_in, c_out = int(weight.shape[1]), int(weight.shape[0])
            kernel = (int(weight.shape[2]), int(weight.shape[3]), int(weight.shape[4]))
            use_fp16 = self._fast_fp16 if fp16 is None else fp16
            dtype_bits = 16 if use_fp16 else 32
            if kernel == (1, 1, 1) and padding == 0 and stride == 1:
                x_in = self._as_fp16(values) if use_fp16 else values
                w_2d = self._weight_1x1(weight_key, c_out, c_in, fp16=use_fp16)
                batch, _, depth, height, width = (int(s) for s in x_in.shape)
                flat = self._mx.reshape(x_in, (batch, c_in, depth * height * width))
                out = self._mx.reshape(
                    self._mx.matmul(w_2d, flat), (batch, c_out, depth, height, width)
                )
                if bias_array is not None:
                    b_in = self._weight(bias_key, fp16=use_fp16)
                    out = out + self._mx.reshape(b_in, (1, c_out, 1, 1, 1))
                return out
            if (
                stride == 1
                and not use_fp16
                and small_channel_conv3d_eligible(
                    values, weight, layout="ncdhw", padding=padding, stride=stride
                )
            ):
                return small_channel_conv3d(
                    values, weight, bias_array, layout="ncdhw", mx=self._mx
                )
            if (
                self._use_nax
                and padding == 1
                and kernel == (3, 3, 3)
                and (
                    stride == 2
                    or (
                        stride == 1
                        and nax_conv3d_beneficial(
                            spatial, c_in, c_out, fused=False, dtype_bits=dtype_bits
                        )
                    )
                )
            ):
                x_in = self._as_fp16(values) if use_fp16 else values
                packed = self._packed_cache.get(
                    weight,
                    layout="ncdhw",
                    dtype=self._mx.float16 if use_fp16 else None,
                    mx=self._mx,
                )
                return nax_conv3d(
                    self._mx.contiguous(x_in),
                    packed,
                    self._zero_bias(c_out) if bias_array is None else bias_array,
                    layout="ncdhw",
                    stride=stride,
                    mx=self._mx,
                )
            x_in = self._as_fp16(values) if use_fp16 else values
            w_in = self._weight(weight_key, fp16=use_fp16)
            b_in = self._weight(bias_key, fp16=use_fp16) if bias_array is not None else None
            if (
                padding == stride == 1
                and b_in is None
                and direct_conv_eligible(x_in, w_in, self._mx)
            ):
                cache_key = (weight_key, use_fp16)
                direct_w = self._direct_weights.get(cache_key)
                if direct_w is None:
                    direct_w = self._mx.contiguous(self._mx.transpose(w_in, (2, 3, 4, 1, 0)))
                    self._direct_weights[cache_key] = direct_w
                return direct_conv(x_in, direct_w, self._mx, transposed=True)
            return conv3d_ncdhw(x_in, w_in, b_in, padding=padding, stride=stride, mx=self._mx)
        x_in = values if values.dtype == self._mx.float32 else values.astype(self._mx.float32)
        return self._operators.conv(
            x_in,
            weight,
            bias_array,
            padding=padding,
            stride=stride,
        )
