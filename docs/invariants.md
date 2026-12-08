# Formal Invariants and Property Tests

`segresnet-mlx` verifies critical numerical, geometric, and contract invariants with Z3 SMT-LIB2 proofs (`tests/proofs/segresnet_invariants.smt2`) and Hypothesis property tests (`tests/test_properties.py`).

## Z3 SMT-LIB2 Proofs (`tests/proofs/segresnet_invariants.smt2`)

Run automatically by `tests/proofs/test_proofs.py` whenever `z3` is available on `PATH`. Every `(check-sat)` asserts the negation of an invariant and is verified `unsat`.

1. **Threshold mask monotonicity and `-0.001` margin (`QF_FP`)** — `src/segresnet_mlx/transforms.py` (`sigmoid_threshold_mask`)
   - For all finite IEEE-754 `float32` logits `x >= 0.0`, `1.0f / (1.0f + exp(-x)) >= 0.5f` under RNE (`0 <= exp(-x) <= 1`).
   - For `-1.0f <= x < -0.001f`, using the exact bound `exp(-x) > 1 + (-x)` preserved by RNE monotonicity, `1.0f / (1.0f + exp(-x)) < 0.5f`.
   - For `x < -1.0f`, `exp(x) < exp(-1) < 0.37f` implies `exp(x) / (1.0f + exp(x)) < 0.5f`.
   - Together these prove that skipping `sigmoid()` evaluation outside `[-0.001, 0.0)` preserves exact `float32` threshold decisions.
2. **Centered single-window padding and crop bounds (`QF_LIA`)** — `src/segresnet_mlx/predictor.py` (`BundlePredictor.predict_logits`)
   - For `0 < size <= roi`, `pad_before = (roi - size) // 2` and `pad_after = (roi - size + 1) // 2` satisfy `pad_before >= 0`, `pad_after >= 0`, `pad_before + size + pad_after == roi`, `0 <= pad_after - pad_before <= 1`, and `pad_before + size <= roi`.
3. **Renal priority merge equivalence (`QF_LIA`)** — `src/segresnet_mlx/medmlx.py` (`postprocess_renal`, `postprocess_streaming`)
   - Reverse-priority assignment (`channels 5..1`), forward first-claim (`channels 1..5`), and `argmax`-based selection produce identical labels in `{0..5}` independently of background channel `0`.
4. **Single-pass label validation soundness (`QF_LIA`)** — `src/segresnet_mlx/medmlx.py` (`_validate_mask`)
   - Summing exact equality counts across distinct allowed labels equals `mask.size` if and only if every voxel belongs to the bundle's label set.
5. **Decoder skip-stack alignment (`QF_LIA`)** — `src/segresnet_mlx/network.py` (`SegResNet._forward`)
   - Retaining `num_up = len(blocks_up)` encoder skips and popping one per decoder stage matches `skips[-(stage + 2)]` at every stage while releasing consumed skip buffers early.
6. **Spatial divisibility by `2^s` (`QF_BV`)** — `src/segresnet_mlx/network.py` (`SegResNet._forward`)
   - For `1 <= s <= 10` and `0 < n <= 2^28` with `n % 2^s == 0`, each stride-2 `3x3x3` padding-1 downsampling `(n - 1) // 2 + 1` equals `n // 2`, remains divisible by `2^(s - 1)`, yields a positive bottleneck `n >> s >= 1`, and recovers `n` exactly after `s` `2x` upsamplings.

## Hypothesis Property Suite (`tests/test_properties.py`)

- **Single-decode NIfTI loading & unit conversion**: `load_volume` matches `medmlx_core.volumes.read_monai_volume`, preserves input bytes, converts meter/mm/micron/unspecified units to mm, and rejects invalid unit codes.
- **Single-window padding/crop equivalence**: `BundlePredictor.predict_logits` fast path matches `sliding_window_inference` across arbitrary valid ROI and overlap settings.
- **Background skip & streaming equivalence**: `postprocess_renal` and `postprocess_streaming` ignore arbitrary finite channel-0 logits and agree bit-for-bit, while rejecting `C <= 1`.
- **Weights finiteness admission**: `load_network` rejects `NaN`, `+inf`, and `-inf` injected into any parameter tensor.
- **Exact integer shape & mask validation**: `preprocess_renal` compares integer shapes without float tolerance, and `_validate_mask` matches `np.unique` in a single pass.
