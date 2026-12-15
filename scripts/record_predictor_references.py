"""Record MONAI sliding-window outputs on HCC-TACE CT crops."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Protocol, cast

import nibabel as nib_runtime
import numpy as np
import torch
from monai.inferers.inferer import SlidingWindowInferer

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from segresnet_mlx._arrays import Float32Array, NumericArray

ROOT = Path(__file__).resolve().parents[1]


class _NiftiImage(Protocol):
    dataobj: object


class _NibabelIo(Protocol):
    def load(self, path: Path) -> _NiftiImage: ...


class _SavezFn(Protocol):
    def __call__(self, file: BinaryIO, /, **kwds: ArrayLike) -> None: ...


class _InfererFn(Protocol):
    def __call__(
        self, inputs: torch.Tensor, network: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor: ...


def _ensure_repo_paths() -> None:
    for folder in (ROOT / "tests", ROOT / "src"):
        text = str(folder)
        if text not in sys.path:
            sys.path.insert(0, text)


def main() -> None:
    """Record source window batches and logits for real multi-channel CT crops."""
    _ensure_repo_paths()
    from fixture_contracts import from_numpy
    from reference_contracts import Spec, seeded_network

    monai = import_module("monai")
    if getattr(monai, "__version__", None) != "1.6.0" or not torch.__version__.startswith("2.14."):
        raise ValueError("MONAI 1.6.0 and Torch 2.14 are required")
    default_ct = Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    ct_path = Path(os.environ.get("MEDMLX_TEST_CT", str(default_ct))).expanduser()
    if not ct_path.is_file():
        raise FileNotFoundError(f"Missing external test CT (set MEDMLX_TEST_CT): {ct_path}")
    nib = cast(_NibabelIo, nib_runtime)
    ct = cast("Float32Array", np.asarray(nib.load(ct_path).dataobj, dtype=np.float32))
    out = ROOT / "work/real-reference"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    savez = cast(_SavezFn, np.savez_compressed)
    for path in (ROOT / "tests/fixtures/darwin-arm64").glob("predictor_*.npz"):
        with np.load(path, allow_pickle=False) as source:
            arrays: dict[str, NumericArray] = {
                key: cast("NumericArray", source[key]) for key in source.files
            }
        metadata = cast(dict[str, object], json.loads(str(arrays["metadata"].item())))
        shape = tuple(int(x) for x in arrays["input_shape"])
        batch, channels, width, height, depth = shape
        samples: list[Float32Array] = []
        for index in range(batch):
            volumes: list[Float32Array] = []
            for channel in range(channels):
                z = 55 + index * 8 + channel * 2
                crop = ct[100 : 100 + width, 210 : 210 + height, z : z + depth]
                volumes.append(np.clip((crop + np.float32(175)) / np.float32(425), 0, 1))
            samples.append(np.stack(volumes))
        image = cast("Float32Array", np.stack(samples).astype(np.float32))
        network: Callable[[torch.Tensor], torch.Tensor]
        if "spec" in metadata:
            rng = np.random.default_rng(cast(int, metadata["seed"]))
            rng.normal(size=shape)
            net_module, _ = seeded_network(cast(Spec, metadata["spec"]), rng)
            network = net_module
        else:
            coefficients = cast(list[tuple[float, float]], arrays["coefficients"].tolist())
            kind = metadata["kind"]

            def standin(
                values: torch.Tensor,
                *,
                kind_name: object = kind,
                ch_count: int = channels,
                coeffs: list[tuple[float, float]] = coefficients,
            ) -> torch.Tensor:
                origin = (
                    values.mean(dim=(2, 3, 4), keepdim=True)
                    if kind_name == "standin_reduction"
                    else values[:, :, :1, :1, :1]
                )
                return torch.cat(
                    [
                        (
                            values[:, i % ch_count : i % ch_count + 1]
                            + origin[:, i % ch_count : i % ch_count + 1]
                        )
                        * float(scale)
                        + float(bias)
                        for i, (scale, bias) in enumerate(coeffs)
                    ],
                    dim=1,
                )

            network = standin

        batches: list[list[int]] = []

        def measured(
            values: torch.Tensor,
            *,
            recorded: list[list[int]] = batches,
            net: Callable[[torch.Tensor], torch.Tensor] = network,
        ) -> torch.Tensor:
            recorded.append(list(values.shape))
            return net(values)

        settings = cast(dict[str, object], metadata["inferer"])
        inferer = cast(
            _InfererFn,
            SlidingWindowInferer(
                roi_size=tuple(cast(list[int], settings["roi_size"])),
                sw_batch_size=cast(int, settings["sw_batch_size"]),
                overlap=cast(float, settings["overlap"]),
            ),
        )
        with torch.inference_mode():
            result = cast("Float32Array", inferer(from_numpy(image), measured).numpy())
        metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT"
        arrays["input"] = image
        arrays["output"] = result
        arrays["window_batches"] = np.asarray(batches)
        arrays["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
        with (out / path.name).open("wb") as handle:
            savez(handle, **arrays)


if __name__ == "__main__":
    main()
