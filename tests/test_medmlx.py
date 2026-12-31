"""End-to-end parity with the MONAI renal bundle and argument rejection before downloads.

The parity fixtures were recorded by running the original bundles' pinned MONAI
transforms on HCC-TACE CT crops.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast

from segresnet_mlx._arrays import Float32Array, NumericArray
from segresnet_mlx._records import RunResult, Runtime

if TYPE_CHECKING:
    from medmlx_core.volume_workspace import VolumeWorkspace

    from segresnet_mlx._types import Array
    from segresnet_mlx.network import SegResNet

import medmlx_core.weights as core_weights
import numpy as np
import pytest
from medmlx_core.declarations import EstimateImage
from medmlx_core.errors import InvalidInputError
from medmlx_core.outputs import validate_outputs
from medmlx_core.volumes import read_volume, write_volume
from reference_data import bundle_fixture, mlx_weights, segresnet_spec, write_inputs

from segresnet_mlx import medmlx
from segresnet_mlx.medmlx import BUNDLES, OUTPUT_NAME, WEIGHTS_NAME, run

RENAL = "renalStructures_CECT_segmentation"
CHANNELS = ("arterial", "venous", "excretory")


def test_renal_estimate_requires_spacing_for_every_phase() -> None:
    """A valid arterial scan cannot establish that both later phases are usable."""
    images: list[EstimateImage] = [
        {"parameter": channel, "shape": [512, 512, 200], "spacing_mm": [0.8, 0.8, 1.6]}
        for channel in CHANNELS
    ]
    assert medmlx.estimate_peak_bytes(arguments={}, images=images, device={}) is not None
    for phase in (1, 2):
        invalid = images.copy()
        invalid[phase] = {**images[phase], "spacing_mm": [0.8, 0.8, 0.0]}
        assert medmlx.estimate_peak_bytes(arguments={}, images=invalid, device={}) is None


@pytest.mark.parametrize(
    "problem",
    [
        "absent-path",
        "corrupt-phase",
        "unknown-precision",
        "non-bool",
        "existing-output",
        "non-bool-streaming",
        "absent-scratch",
    ],
)
def test_registered_runners_reject_arguments_before_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Each category of bad argument fails before any weight download."""

    def download(model_id: str) -> NoReturn:
        """Fail the test if weights are fetched before the arguments are checked."""
        pytest.fail(f"downloaded {model_id} before checking arguments")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    output = tmp_path / "out"
    image_paths = {channel: str(tmp_path / f"{channel}.nii.gz") for channel in CHANNELS}
    for path in image_paths.values():
        write_volume(path, np.zeros((2, 2, 2), dtype=np.float32), np.eye(4), dtype=np.float32)
    arguments: dict[str, object] = {"output_dir": str(output), "image_paths": image_paths}
    if problem == "corrupt-phase":
        Path(image_paths["excretory"]).write_bytes(b"invalid NIfTI")
    elif problem == "absent-path":
        image_paths[CHANNELS[0]] = str(tmp_path / "absent.nii.gz")
    elif problem == "unknown-precision":
        arguments["precision"] = "fp16"
    elif problem == "non-bool":
        arguments["overwrite"] = "false"
    elif problem == "non-bool-streaming":
        arguments["streaming"] = "false"
    elif problem == "absent-scratch":
        arguments.update(streaming=True, scratch_dir=str(tmp_path / "missing-scratch"))
    else:
        output.mkdir()
        (output / OUTPUT_NAME).write_bytes(b"previous")
    # Arguments are deliberately mistyped, so call through an untyped signature.
    runner: Callable[..., RunResult] = run
    with pytest.raises(InvalidInputError):
        runner(**arguments)


@pytest.mark.mlx
def test_registered_streaming_runner_preserves_upstream_labels_and_cleans_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    arrays, _ = bundle_fixture("renal")
    spec = segresnet_spec(json.loads(str(arrays["runner::spec"])))
    monkeypatch.setitem(BUNDLES, RENAL, replace(BUNDLES[RENAL], spec=spec, roi_size=(8, 8, 8)))
    weights = tmp_path / "weights"
    weights.mkdir()
    mx.save_safetensors(str(weights / WEIGHTS_NAME), mlx_weights(arrays, mx, "runner::weight::"))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    result = run(
        image_paths=write_inputs(tmp_path, "renal", "axis"),
        weights_path=str(weights),
        output_dir=str(tmp_path / "out"),
        streaming=True,
        scratch_dir=str(scratch),
    )
    np.testing.assert_array_equal(
        read_volume(result["outputs"]["mask"]).data,
        arrays["axis::runner_mask"],
    )
    assert result["details"].get("streaming") is True
    _, artifacts = validate_outputs(result)
    assert artifacts["mask"]["kind"] == "label_map"
    assert artifacts["mask"].get("grid_of") == "image_paths.arterial"
    assert artifacts["mask"].get("labels") == [
        {"value": value, "name": name} for value, name in BUNDLES[RENAL].labels.items()
    ]
    assert not list(scratch.iterdir())


@pytest.mark.mlx
def test_loaded_model_reproduces_upstream_masks_across_studies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One loaded network gives each study's upstream mask in turn, then rejects reuse."""
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    arrays, _ = bundle_fixture("renal")
    spec = segresnet_spec(json.loads(str(arrays["runner::spec"])))
    monkeypatch.setitem(BUNDLES, RENAL, replace(BUNDLES[RENAL], spec=spec, roi_size=(8, 8, 8)))
    weights = tmp_path / "weights"
    weights.mkdir()
    mx.save_safetensors(str(weights / WEIGHTS_NAME), mlx_weights(arrays, mx, "runner::weight::"))
    cases = ("axis", "oblique", "flipped")
    with medmlx.load_model(weights_path=str(weights)) as model:
        for case in cases:
            result = model.run(
                image_paths=write_inputs(tmp_path, "renal", case),
                output_dir=str(tmp_path / case),
            )
            np.testing.assert_array_equal(
                read_volume(result["outputs"]["mask"]).data, arrays[f"{case}::runner_mask"]
            )
    with pytest.raises(RuntimeError):
        model.run(
            image_paths=write_inputs(tmp_path, "renal", "axis"), output_dir=str(tmp_path / "x")
        )


@pytest.mark.parametrize("case", ["axis", "flipped", "oblique"])
@pytest.mark.parametrize("suffix", ["runner", "runner_decoder"])
@pytest.mark.mlx
def test_runner_matches_the_original_upstream_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    suffix: str,
) -> None:
    """Compare seeded runner logits and masks with recorded MONAI pipelines."""
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    arrays, _ = bundle_fixture("renal")
    spec = segresnet_spec(json.loads(str(arrays[f"{suffix}::spec"])))
    monkeypatch.setitem(BUNDLES, RENAL, replace(BUNDLES[RENAL], spec=spec, roi_size=(8, 8, 8)))
    predict = medmlx.predict

    def measured(
        network: SegResNet,
        image: Float32Array | Array,
        config: medmlx.Bundle,
        *,
        workspace: VolumeWorkspace | None = None,
    ) -> tuple[Float32Array, Runtime]:
        """Check raw logits against the recording before returning the runtime record."""
        output, runtime = predict(network, image, config, workspace=workspace)
        # Torch and MLX accumulate convolutions differently. Seeded raw logits allow 1e-6.
        np.testing.assert_allclose(
            output, cast(NumericArray, arrays[f"{case}::{suffix}_logits"]), rtol=0, atol=1e-6
        )
        return output, runtime

    monkeypatch.setattr(medmlx, "predict", measured)
    weights = tmp_path / "weights"
    weights.mkdir()
    mx.save_safetensors(str(weights / WEIGHTS_NAME), mlx_weights(arrays, mx, f"{suffix}::weight::"))
    result = run(
        image_paths=write_inputs(tmp_path, "renal", case),
        weights_path=str(weights),
        output_dir=str(tmp_path / "out"),
    )
    written = read_volume(result["outputs"]["mask"])
    # The label map must agree exactly, including class priority and threshold ties.
    assert np.array_equal(written.data, arrays[f"{case}::{suffix}_mask"])


@pytest.mark.parametrize("precision", ["fast-fp32", "fast-fp16"])
@pytest.mark.mlx
def test_runner_fast_precisions_report_precision_and_valid_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    precision: Literal["fast-fp32", "fast-fp16"],
) -> None:
    """Fast NAX precisions run end-to-end through the registered runner."""
    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    arrays, _ = bundle_fixture("renal")
    spec = segresnet_spec(json.loads(str(arrays["runner_decoder::spec"])))
    monkeypatch.setitem(BUNDLES, RENAL, replace(BUNDLES[RENAL], spec=spec, roi_size=(8, 8, 8)))
    weights = tmp_path / "weights"
    weights.mkdir()
    mx.save_safetensors(
        str(weights / WEIGHTS_NAME), mlx_weights(arrays, mx, "runner_decoder::weight::")
    )
    result = run(
        image_paths=write_inputs(tmp_path, "renal", "axis"),
        weights_path=str(weights),
        output_dir=str(tmp_path / f"out_{precision}"),
        precision=precision,
    )
    assert result["details"]["precision"] == precision
    validate_outputs(result)
    written = read_volume(result["outputs"]["mask"])
    assert set(np.unique(written.data).tolist()) <= set(BUNDLES[RENAL].labels)
