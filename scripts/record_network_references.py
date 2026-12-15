"""Record seeded MONAI SegResNet graphs on HCC-TACE CT crops."""

from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Protocol, cast

import nibabel as nib_runtime
import numpy as np
import torch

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


def _ensure_repo_paths() -> None:
    for folder in (ROOT / "tests", ROOT / "src"):
        text = str(folder)
        if text not in sys.path:
            sys.path.insert(0, text)


def main() -> None:
    """Run the source model and recorded encoder boundaries with real CT channels."""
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
    for name in ("segresnet_nontrainable", "segresnet_no_decoder", "segresnet_deconv"):
        with np.load(
            ROOT / "tests/fixtures/darwin-arm64" / f"{name}.npz", allow_pickle=False
        ) as data:
            arrays: dict[str, NumericArray] = {
                key: cast("NumericArray", data[key]) for key in data.files
            }
        metadata = cast(dict[str, object], json.loads(str(arrays["metadata"].item())))
        spec = cast(Spec, metadata["spec"])
        channels = spec["in_channels"]
        cases: list[Float32Array] = []
        for batch in range(2):
            frames: list[Float32Array] = []
            for channel in range(channels):
                z = 55 + batch * 8 + channel * 2
                volume = ct[100:104, 210:216, z : z + 8]
                frames.append(np.clip((volume + np.float32(175)) / np.float32(425), 0, 1))
            cases.append(np.stack(frames))
        image = cast("Float32Array", np.stack(cases).astype(np.float32))
        network, _ = seeded_network(
            spec, np.random.default_rng(cast(int, metadata["seed"])), dtype=np.float64
        )
        with torch.inference_mode():
            tensor = from_numpy(image)
            result = network(tensor)
            initial = network.convInit(tensor)
            residual = network.down_layers[0][1](network.down_layers[0][0](initial))
            arrays["input"] = image
            arrays["output"] = cast("Float32Array", result.numpy())
            arrays["encoder_initial"] = cast("Float32Array", initial.numpy())
            arrays["encoder_residual"] = cast("Float32Array", residual.numpy())
            if len(spec["blocks_down"]) > 1:
                downsampled = network.down_layers[1][0](residual)
                arrays["encoder_downsampled"] = cast("Float32Array", downsampled.numpy())
                arrays["encoder_output"] = cast(
                    "Float32Array", network.down_layers[1][1](downsampled).numpy()
                )
        metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT"
        arrays["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
        with (out / f"{name}.npz").open("wb") as handle:
            savez(handle, **arrays)


if __name__ == "__main__":
    main()
