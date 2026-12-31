# Technical notes

These notes cover the runtime options that change memory or run time, and what
each measurement showed. The [README](../README.md) covers usage.

| Topic | Result |
| :--- | :--- |
| [Window stitching](#device-side-window-stitching) | `accumulation="mlx"` gives bit-identical logits and adds a fixed slab of device memory |
| [Renal runner](#renal-runner-measurements) | Corner reuse cuts the full run from 5.884 to 5.355 s; a single NIfTI read cuts loading by 43.4% |
| [Staged evaluation](#staged-network-evaluation) | Peak MLX 4.34 → 2.81 GB on the kidney crop, same masks |
| [MLX buffer cache](#mlx-buffer-cache-during-inference) | The tested caps reduced memory use and increased run time by 6% to 19% |

## Device-side window stitching

`predict_logits(..., accumulation="mlx")` keeps the padded input, window patches
and an ROI-depth FP32 score/count slab on Metal and exports completed planes
only. The default `accumulation="numpy"` blends on the host. The MLX route uses
`sliding_window_inference(accumulation="mlx")` from `medmlx-core`.

The comparison used two 3-channel 96^3 crops of the HCC-TACE-Seg HCC_063
contrast CT with liver voxels retained, the recorded decoder-network fixture
weights, Gaussian blending and overlap 0.25. ROI 32^3 used window batch 2 and
ROI 64^3 used window batch 1.

| Comparison | Result |
| :--- | :--- |
| `accumulation="mlx"` vs `"numpy"` logits | bit-identical (max abs difference 0) |
| `"numpy"` vs the previous release's predictor | bit-identical |
| Argmax masks, `"mlx"` vs `"numpy"` | 0 differing voxels of 1,769,472 |
| Six recorded MONAI predictor fixtures, `"mlx"` vs `"numpy"` | bit-identical; both within 1e-6 of MONAI (largest 8.9e-8) |

The slab adds a fixed device allocation of one ROI-depth of scores and counts.
Peak MLX memory on the 96^3 crops:

| ROI | Metal slabs | Host blending |
| :--- | ---: | ---: |
| 32^3 | 59 MB | 28 MB |
| 64^3 | 156 MB | 116 MB |

## Renal runner measurements

Corner reuse cut both transform times, and a single NIfTI read cut loading time
by 43.4%. Both patches are in the runner. Setup for this section and the cache
sweep below:

- **Runner and host:** `segresnet-renal-cect` on an Apple M1 Max with 64 GB,
  macOS 27.2.1, MLX 0.32.4 and `medmlx-core` 0.3.1. The baseline was the
  pre-patch single-volume runner.
- **Input:** a 270×160×63 crop of the HCC-TACE-Seg HCC_063 contrast CT, voxel
  ranges `[108:378, 217:377, 13:76]` on the prepared LPS grid, supplied to all
  three phase inputs. The runner resampled it to 290×172×195 and used 36
  windows with the default `source-fp32` precision, 96³ ROI, batch size 4 and
  overlap 0.25.
- **Design:** fresh workers alternated over ten paired rounds for loading and
  six for each transform. Preprocessing used preloaded voxels. Postprocessing
  used the same baseline model logits and inverse geometry in every worker.

Each cell shows the median warm time in milliseconds and peak process footprint
in decimal MB.

| Measured stage | Baseline (ms / MB) | Corner reuse (ms / MB) | Single NIfTI read (ms / MB) |
| :--- | ---: | ---: | ---: |
| Load three inputs | 162.8 / 94.3 | — | 92.2 / 93.4 |
| `preprocess_renal` | 1295.1 / 612.1 | 969.4 / 618.9 | 1296.3 / 611.4 |
| `postprocess_renal` | 617.1 / 485.4 | 434.6 / 547.1 | 619.4 / 482.3 |

- **Single NIfTI read:** loading was 43.1–43.5% faster (paired interval).
  Warm preprocessing and postprocessing changed by −2.5% to +1.3% and −0.5% to
  +2.8%.
- **Corner reuse:** both transform times fell. Peak postprocessing footprint
  rose by 12.7% (paired interval +12.0% to +15.1%). The full-run comparison
  below qualified it for adoption on both CT sizes.
- A dash marks an unmeasured comparison.

### Full-run variants

Full-run calls included loading weights and inputs, both transforms, inference
and compressed mask writing. Six paired rounds cover the five-variant order
schedule. A separate balanced ten-round pair read `details.peak_mlx_bytes`
after a single run in each fresh worker.

| Measured full-run variant | First call (s) | Warm call (s) | Peak process footprint (decimal MB) | Peak MLX (decimal MB) |
| :--- | ---: | ---: | ---: | ---: |
| Baseline, host blending | 5.884 | 5.794 | 7912.7 | 4056.0 |
| Corner reuse | 5.355 | 5.305 | 8003.7 | 4056.0 |
| Single NIfTI read | 5.814 | 5.742 | 7932.1 | 4056.0 |
| Both host patches | 5.288 | 5.238 | 8002.0 | 4056.0 |
| Baseline with Metal blending | 5.660 | 5.571 | 8686.6 | 4436.3 |

Each host patch produced bit-identical loaded data, preprocessing, inverse
resampling and masks on the recorded real-CT fixtures and on the larger crop
with its original affine and with 0.2 mm of x/z shear per slice. Saved masks
matched byte for byte on the timed crop. Metal blending matched the host logits
and labels bit for bit on that crop and added 380.3 MB of peak MLX memory.

## Staged network evaluation

Staged evaluation cut peak MLX allocation on the 270×160×63 kidney-region crop
from **4.34 to 2.81 GB**, with a full runner call of 2.25 s before and 2.31 s
after. The network evaluates each block at its two largest resolutions before
building the next, and a full-resolution residual block evaluates its first
convolution before building the second. The operations are unchanged. The
`fast-fp16` tier keeps one graph per batch. Its peak was already the lowest, and
the barriers slowed it from 76 to 88 ms per batch.

| Input | Peak MLX before → after | Masks |
| :--- | ---: | :--- |
| 270×160×63 kidney-region crop | 4.34 → 2.81 GB | byte for byte |
| Whole 512×512×99 scan | 5.94 → 4.12 GB | byte for byte |

Setup: Apple M5 Max, MLX 0.32.5, default `source-fp32` precision, HCC_063
contrast CT supplied to all three phase inputs.

For one batch of four windows from the whole scan, the logits matched bit for
bit in every precision mode:

| Precision | Peak MLX before → after (GB) | Batch time before → after (ms) |
| :--- | ---: | ---: |
| `source-fp32` | 4.056 → 2.526 | 243 → 243 |
| `fast-fp32` | 3.594 → 2.516 | 172 → 174 |
| `fast-fp16` | 2.082 → 2.082 | 76 → 79 |
| `compensated-fp32` | 3.572 → 1.930 | 5977 → 6047 |
| `compensated-fp48`, one window | 2.921 → 1.499 | 2821 → 2774 |

Each batch time is the best of three calls in one process (one call for
`compensated-fp48`), and each peak is the MLX allocator peak after a reset
before the call.

## MLX buffer cache during inference

By default, `medmlx-core` limits MLX's free buffer cache to 512 MiB, 1 GiB or
2 GiB based on system memory. Set `MEDMLX_MLX_CACHE_LIMIT_MB` to a size in MiB
to override that limit or to `off` to leave the MLX setting unchanged.

In the uncapped run below, the 8.20 GB process high-water mark included 7.12 GB of
cached MLX buffers. With the cache disabled the same probe peaked at 4.00 GB.

The uncapped runner was sampled on the HCC_063 crop with the single NIfTI read
and default host stitching, on the Apple M1 Max with MLX 0.32.4. MLX allocator
counters and macOS physical footprint were sampled at stage boundaries and
about every 4 ms during the run. Memory in the table is in decimal MB.

| Stage | Active MLX | Cached MLX | Peak active MLX | Current process footprint |
| :--- | ---: | ---: | ---: | ---: |
| After loading CT and weights | 75.9 | 57.1 | 133.0 | 322.1 |
| After preprocessing | 75.9 | 57.1 | 133.0 | 837.9 |
| End of inference, before clearing the cache | 75.9 | 7118.7 | 4056.0 | 8200.5 |
| After inference | 75.9 | 0.0 | 4056.0 | 7258.0 |
| After postprocessing | 75.9 | 0.0 | 4056.0 | 1177.7 |

What made up the 8.20 GB high-water mark:

- **Cached MLX buffers:** 7.12 GB (87%).
- **Live MLX allocations:** 76 MB, mainly model weights.
- **Host arrays:** three source CT arrays (32.7 MB total), the preprocessed
  input (116.7 MB) and the stitched logits (233.4 MB). The host stitcher's
  38.9 MB count grid had already gone out of scope.
- **Remainder:** about 623 MB of other process and driver memory. The counters
  do not attribute it further.

The MLX cache counter dropped immediately at the clear, while macOS footprint
fell through postprocessing.

With the cache disabled during inference, the highest simultaneous sample had
2.87 GB of active MLX memory and an empty cache. The host stitcher uses a
233.4 MB score volume and a 38.9 MB count grid. After preprocessing, the three
decoded CT arrays can be released once the runner retains the arterial shape
and affine for validation and writing. Those buffers total 32.7 MB on the crop
and 311.4 MB on the full CT. On the 550×550×307 full-CT inference grid, the
preprocessed input, scores and count grid occupy 1.11 GB, 2.23 GB and 371 MB.
The effect of releasing the source CTs earlier on peak footprint was not
measured.

### Cache limit sweep

Every cache limit lowered process footprint, and every limit slowed the run.
The 2 GiB limit was the fastest capped variant on both inputs and lowered
footprint by 21.5% on the crop and 12.6% on the full CT. Even then, each
full-run wall-time interval was entirely above the allowed +3%.

- **Runs:** `medmlx-core` 0.3.1, cached checkpoint revision `6b9f350`, one scan
  supplied to all three phase inputs. Inputs were the 270×160×63 crop and the
  complete 512×512×99 HCC_063 contrast CT, which at 0.8 mm resampled to
  550×550×307 and used 256 windows with the same settings as the crop.
- **Design:** six balanced rounds per input, with one uncounted warm-up process
  per variant. The six variants differed only in the cache limit set for
  inference through `mx.set_cache_limit`. Each fresh process imported the
  runtime, loaded inputs and weights, ran preprocessing, inference and
  postprocessing, and wrote the compressed NIfTI mask.
- **Metrics:** `/usr/bin/time -p` for process wall time outside the GPU lock
  wait, the runner's `details.seconds` for inference, `details.peak_mlx_bytes`
  for active MLX peak, and macOS's lifetime physical footprint counter for
  process peak.

The table gives medians across the counted processes and 96.9% paired intervals
for wall-time change. Memory units are decimal MB.

| Input | Cache limit | Wall (s) | Inference (s) | Peak MLX (MB) | Peak footprint (MB) | Wall-time change, 96.9% interval |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| HCC_063 crop | Uncapped | 5.955 | 3.633 | 4056.0 | 8189.6 | — |
| HCC_063 crop | 0 | 7.030 | 4.708 | 4056.0 | 3995.7 | +17.5% to +18.8% |
| HCC_063 crop | 256 MiB | 7.000 | 4.678 | 4056.0 | 4013.8 | +17.3% to +18.2% |
| HCC_063 crop | 512 MiB | 6.710 | 4.393 | 4056.0 | 5081.4 | +12.4% to +13.1% |
| HCC_063 crop | 1 GiB | 6.545 | 4.223 | 4056.0 | 5592.8 | +9.4% to +11.5% |
| HCC_063 crop | 2 GiB | 6.330 | 4.003 | 4056.0 | 6430.3 | +5.9% to +7.1% |
| HCC_063 full CT | Uncapped | 46.235 | 25.500 | 4056.0 | 14685.0 | — |
| HCC_063 full CT | 0 | 54.760 | 34.168 | 4056.0 | 10093.3 | +17.9% to +19.0% |
| HCC_063 full CT | 256 MiB | 54.615 | 34.001 | 4056.0 | 10109.5 | +17.6% to +19.0% |
| HCC_063 full CT | 512 MiB | 52.430 | 31.856 | 4056.0 | 11251.2 | +12.7% to +14.3% |
| HCC_063 full CT | 1 GiB | 51.035 | 30.460 | 4056.0 | 11830.7 | +9.9% to +11.0% |
| HCC_063 full CT | 2 GiB | 49.230 | 28.624 | 4056.0 | 12829.2 | +5.9% to +7.0% |

All 36 counted masks per input matched byte for byte.

### Corner reuse, paired full-run comparison

Corner reuse cut full-run wall time by 8.4% to 9.0% on the crop and 11.0% to
11.7% on the full CT, with footprint changes of at most 0.33% in any pair. The
comparison used the single-read renal runner and MLX's default cache limit on
the same M1 Max, alternating the baseline and the corner-reuse patch over eight
counted rounds per input with the timing and memory counters above.

| Input | Wall (s), baseline → patch | Wall-time change, 99.2% interval | Peak footprint (MB), baseline → patch | Footprint change | Peak MLX (MB), baseline → patch |
| :--- | ---: | :--- | ---: | ---: | ---: |
| HCC_063 crop | 5.960 → 5.445 | −9.0% to −8.4% | 8190.7 → 8194.8 | +0.05% | 4056.0 → 4056.0 |
| HCC_063 full CT | 46.135 → 40.920 | −11.7% to −11.0% | 14682.0 → 14694.2 | +0.08% | 4056.0 → 4056.0 |

All 16 counted masks per input matched byte for byte. Both variants on both
inputs recorded the same MLX peak range of 4,056,027,300 to 4,056,027,820 bytes.
The largest process footprint increases in individual pairs were 0.12% on the
crop and 0.33% on the full CT, below the 2% limit. Median inference time stayed
at 3.63 s on the crop and 25.46 s on the full CT.

### Restoring from cropped window logits

For a volume thinner than the 96-voxel ROI, gathering from the plane range
cuts wall time by 27.3% to 27.8% and postprocessing by about 79%. Such a volume
is padded for inference, and its logits come back as a cropped view of the
padded array. `ndarray.take` makes a non-contiguous source C-contiguous before
it gathers, so each resampling block copied the whole logits volume to read a
few planes ([NumPy 2.5.4 take implementation](https://github.com/numpy/numpy/blob/v2.5.4/numpy/_core/src/multiarray/item_selection.c#L223-L237)).
For a non-contiguous source the resampler now gathers each block's depth planes
from that block's own range of planes. Contiguous logits take the same path as
before.

The comparison used slices 40 to 59 of the HCC_063 contrast CT (512×512×20 at
0.86×0.86×2.5 mm) for all three phase inputs on the same M1 Max. The runner
resampled the slab to 550×550×60 and padded it to 96 planes, alternating the
corner-reuse runner with and without the plane-range gather over six counted
rounds with the timing and memory counters above.

| Measure | Corner reuse | With plane-range gather | 96.9% paired interval |
| :--- | ---: | ---: | :--- |
| Wall (s) | 13.115 | 9.475 | −27.8% to −27.3% |
| Postprocessing and writing (s) | 4.557 | 0.956 | −79.2% to −78.7% |
| Inference (s) | 6.186 | 6.182 | −0.3% to +0.1% |
| Peak footprint (MB) | 9596.2 | 9594.0 | −0.1% to +0.4% |
| Peak MLX (MB) | 4056.0 | 4056.0 | unchanged |

All seven written masks per variant, including the warm-up, matched byte for
byte.
