"""Record MONAI NIfTI reader behavior on HCC-TACE CT with controlled forms."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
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
    def Nifti1Header(self, raw: bytes) -> object: ...
    def Nifti1Image(self, data: Float32Array, affine: object, header: object) -> _NiftiImage: ...
    def save(self, image: _NiftiImage, path: Path) -> None: ...


class _Reader(Protocol):
    def __call__(self, path: str) -> tuple[torch.Tensor, Mapping[str, object]]: ...


class _SavezFn(Protocol):
    def __call__(self, file: BinaryIO, /, **kwds: ArrayLike) -> None: ...


def main() -> None:
    """Read real CT voxels under the pre-existing qform and sform test cases."""
    monai = import_module("monai")
    if getattr(monai, "__version__", None) != "1.6.0" or not torch.__version__.startswith("2.14."):
        raise ValueError("MONAI 1.6.0 and Torch 2.14 are required")
    default_ct = Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    ct_path = Path(os.environ.get("MEDMLX_TEST_CT", str(default_ct))).expanduser()
    if not ct_path.is_file():
        raise FileNotFoundError(f"Missing external test CT (set MEDMLX_TEST_CT): {ct_path}")
    nib = cast(_NibabelIo, nib_runtime)
    ct = cast(
        "Float32Array",
        np.asarray(nib.load(ct_path).dataobj, dtype=np.float32)[100:109, 210:218, 55:61],
    )
    with np.load(
        ROOT / "tests/fixtures/darwin-arm64/nifti_reader.npz", allow_pickle=False
    ) as source:
        arrays: dict[str, NumericArray] = {
            key: cast("NumericArray", source[key]) for key in source.files
        }
    metadata = cast(dict[str, object], json.loads(str(arrays["metadata"].item())))
    metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT"
    metadata.pop("seed", None)
    arrays["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
    transforms_mod = import_module("monai.transforms")
    reader = cast(
        _Reader,
        transforms_mod.LoadImage(reader="NibabelReader", image_only=False, dtype=np.float32),
    )
    with tempfile.TemporaryDirectory(prefix="segresnet-reader-") as temp:
        for name in cast(list[str], metadata["cases"]):
            header = nib.Nifti1Header(arrays[f"{name}::header"].tobytes())
            image = nib.Nifti1Image(ct, None, header)
            path = Path(temp) / f"{name}.nii.gz"
            nib.save(image, path)
            loaded, facts = reader(str(path))
            arrays[f"{name}::nifti"] = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            arrays[f"{name}::data"] = cast("Float32Array", loaded.numpy())
            arrays[f"{name}::affine"] = np.asarray(
                cast("ArrayLike", facts["affine"]), dtype=np.float64
            )
    destination = ROOT / "work/real-reference/nifti_reader.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    savez = cast(_SavezFn, np.savez_compressed)
    with destination.open("wb") as handle:
        savez(handle, **arrays)


if __name__ == "__main__":
    main()
