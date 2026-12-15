"""Avoid moving residual activations between NCDHW and NDHWC on M1 through M4."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from medmlx_core.runtime import supports_pre_nax_simdgroup_conv

if TYPE_CHECKING:
    from medmlx_core.typing import MetalKernel, MlxRuntime

    from segresnet_mlx._types import Array


def direct_conv_eligible(x: Array, weight: Array, mx: MlxRuntime) -> bool:
    """Require whole spatial strips and channel tiles in the MLX 0.32.5 FP32 MMA path."""
    if x.ndim != 5:
        return False
    channels, width = x.shape[1], x.shape[-1]
    return (
        channels in (32, 64, 128)
        and weight.shape == (channels, channels, 3, 3, 3)
        and x.dtype == weight.dtype
        and x.dtype in (mx.float16, mx.float32)
        and (width % 32 == 0 or width % 24 == 0)
        and 0 < x.size < 1 << 32
        # Disabling NAX on newer GPUs does not select the older reduction order.
        and supports_pre_nax_simdgroup_conv(mx)
    )


_SOURCE = """
    // One SIMD group owns M groups of eight adjacent voxels and 32 channels.
    uint start = (thread_position_in_grid.x / 32) * (8 * M);
    if (start >= B * D * H * W) return;
    uint col = threadgroup_position_in_grid.y * 32;
    uint lane = thread_index_in_simdgroup;
    uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
    uint pair = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    constexpr uint P = D * H * W;
    uint batch = start / P;
    int x0 = int(start % W + row);
    int y0 = int(start / W % H);
    int z0 = int(start / (W * H) % D);
    float2 acc[M][4];
    #pragma unroll
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = float2(0.f);

    // Match MLX's implicit GEMM: 16 channels per block, then D/H/W taps,
    // then two eight-wide matrix products. Round only on the final store.
    for (int block = 0; block < C; block += 16) {
        for (int tap = 0; tap < 27; ++tap) {
            int z = z0 + tap / 9 - 1;
            int y = y0 + tap / 3 % 3 - 1;
            int left = x0 + tap % 3 - 1;
            bool valid = uint(z) < D && uint(y) < H;
            uint spatial = (uint(z) * H + uint(y)) * W + uint(left);
            #pragma unroll
            for (int k = block; k < block + 16; k += 8) {
                float2 a[M], w[4];
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    int x = left + 8 * i;
                    uint index = (batch * C + k + pair) * P + spatial + 8 * i;
                    // Keep lanes together at the boundary. Both addresses must be valid
                    // before select replaces the padded pair with positive zeros.
                    bool keep = valid && uint(x) < W;
                    uint safe = keep ? index : 0u;
                    a[i] = select(float2(0.f), float2(X[safe], X[safe + P]), keep);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint index = (tap * C + k + row) * C + col + j * 8 + pair;
                    w[j] = float2(F[index], F[index + 1]);
                }
                #pragma unroll
                for (int i = 0; i < M; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_float8x8 am, wm, cm;
                        am.thread_elements()[0] = a[i].x;
                        am.thread_elements()[1] = a[i].y;
                        wm.thread_elements()[0] = w[j].x;
                        wm.thread_elements()[1] = w[j].y;
                        cm.thread_elements()[0] = acc[i][j].x;
                        cm.thread_elements()[1] = acc[i][j].y;
                        simdgroup_multiply_accumulate(cm, am, wm, cm);
                        acc[i][j] = float2(cm.thread_elements()[0], cm.thread_elements()[1]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < 4; ++j) {
            uint c = col + j * 8 + pair;
            uint p = (batch * C + c) * P + start % P + row + i * 8;
            Y[p] = acc[i][j].x;
            Y[p + P] = acc[i][j].y;
        }
    }
"""


@lru_cache(maxsize=4)
def _kernel(mx: MlxRuntime) -> MetalKernel:
    return mx.fast.metal_kernel(
        name="segresnet_direct_conv",
        input_names=["X", "F"],
        output_names=["Y"],
        header="#include <metal_simdgroup_matrix>\n",
        source=_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def direct_conv(
    x: Array, weight: Array, mx: MlxRuntime, *, transposed: bool = False
) -> Array:
    """Compute a bias-free, stride-one 3³ convolution with one voxel of zero padding."""
    batch, channels, depth, height, width = x.shape
    fragments = 4 if width % 32 == 0 else 3
    strips = batch * depth * height * width // (8 * fragments)
    packed_weight = weight if transposed else mx.transpose(weight, (2, 3, 4, 1, 0))
    return _kernel(mx)(
        inputs=[x, packed_weight],
        template=[
            ("B", batch), ("C", channels), ("D", depth),
            ("H", height), ("W", width), ("M", fragments),
        ],
        grid=(strips * 32, channels // 32, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
