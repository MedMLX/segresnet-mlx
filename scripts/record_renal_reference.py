"""Record the pinned renal bundle on aligned HCC-TACE CT inputs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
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

    from segresnet_mlx._arrays import Float32Array, Float64Array, NumericArray

ROOT = Path(__file__).resolve().parents[1]


class _NiftiImage(Protocol):
    dataobj: object


class _NibabelIo(Protocol):
    def load(self, path: Path) -> _NiftiImage: ...
    def Nifti1Image(self, data: Float32Array, affine: Float64Array) -> _NiftiImage: ...
    def save(self, image: _NiftiImage, path: Path) -> None: ...


class _TensorWrapper(Protocol):
    def numpy(self) -> Float32Array: ...


class _MetaTensor(Protocol):
    def as_tensor(self) -> _TensorWrapper: ...


class _Transform(Protocol):
    def __call__(self, payload: dict[str, object]) -> dict[str, object]: ...


class _InfererFn(Protocol):
    def __call__(self, inputs: torch.Tensor, network: object) -> torch.Tensor: ...


class _BundleTransforms(Protocol):
    ConcatImages: Callable[..., object]
    MergeClassesd: Callable[..., object]


class _SavezFn(Protocol):
    def __call__(self, file: BinaryIO, /, **kwds: ArrayLike) -> None: ...


def _ensure_repo_paths() -> None:
    for folder in (ROOT / "tests", ROOT / "src"):
        text = str(folder)
        if text not in sys.path:
            sys.path.insert(0, text)


def main() -> None:
    """Run source renal transforms and two seeded graph variants on real CT."""
    _ensure_repo_paths()
    from reference_contracts import Network, Spec, seeded_network

    monai = import_module("monai")
    data_mod = import_module("monai.data")
    transforms_mod = import_module("monai.transforms")
    meta_tensor = cast(Callable[[torch.Tensor], object], data_mod.MetaTensor)
    compose = cast(Callable[[list[object]], _Transform], transforms_mod.Compose)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    if getattr(monai, "__version__", None) != "1.6.0" or not torch.__version__.startswith("2.14."):
        raise ValueError("MONAI 1.6.0 and Torch 2.14 are required")
    if args.bundle.name != "8ccbcd9573c004dc435d1913c0459ccd1a110ed1":
        raise ValueError("Supply the pinned renal bundle snapshot")
    spec = importlib.util.spec_from_file_location(
        "renal_transforms", args.bundle / "scripts/my_transforms.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load renal bundle transforms")
    source_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source_mod)
    source = cast(_BundleTransforms, source_mod)
    keys = ["artery", "vein", "excret"]
    pre = compose(
        [
            transforms_mod.LoadImaged(keys=keys, image_only=False),
            transforms_mod.EnsureChannelFirstd(keys=keys),
            transforms_mod.Orientationd(keys=keys, axcodes="LPS"),
            transforms_mod.Spacingd(keys=keys, pixdim=(0.8, 0.8, 0.8), mode="bilinear"),
            source.ConcatImages(keys_merge=keys, keys_out="image"),
            transforms_mod.ScaleIntensityRanged(
                keys="image", a_min=-1000, a_max=1000, b_min=0, b_max=1, clip=True
            ),
            transforms_mod.EnsureTyped(keys="image"),
        ]
    )
    post = compose(
        [
            transforms_mod.Invertd(
                keys="pred", transform=pre, orig_keys="artery", nearest_interp=False, to_tensor=True
            ),
            transforms_mod.Activationsd(keys="pred", sigmoid=True),
            transforms_mod.AsDiscreted(keys="pred", threshold=0.5),
            source.MergeClassesd(keys="pred"),
        ]
    )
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
        ROOT / "tests/fixtures/darwin-arm64/medmlx_renal.npz", allow_pickle=False
    ) as fixture:
        arrays: dict[str, NumericArray] = {
            key: cast("NumericArray", fixture[key]) for key in fixture.files
        }
    metadata = cast(dict[str, object], json.loads(str(arrays["metadata"].item())))
    metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT (same scan in all three channels)"
    torch.set_num_threads(1)
    models: dict[str, Network] = {}
    for suffix, seed in (("runner", 5), ("runner_decoder", 6)):
        model_spec = cast(Spec, json.loads(str(arrays[f"{suffix}::spec"].item())))
        models[suffix] = seeded_network(model_spec, np.random.default_rng(seed), scale=0.2)[0]
    inferer = cast(
        _InfererFn, SlidingWindowInferer(roi_size=(8, 8, 8), sw_batch_size=4, overlap=0.25)
    )
    with tempfile.TemporaryDirectory(prefix="segresnet-renal-") as temp:
        for case in cast(list[dict[str, object]], metadata["cases"]):
            name = cast(str, case["case"])
            saved_case = cast(dict[str, object], case["saved"])
            affine = np.asarray(cast("ArrayLike", saved_case["affine"]), dtype=np.float64)
            paths: dict[str, object] = {}
            for role in keys:
                path = Path(temp) / f"{name}_{role}.nii.gz"
                nib.save(nib.Nifti1Image(ct, affine), path)
                paths[role] = str(path)
                arrays[f"{name}::{role}"] = np.frombuffer(path.read_bytes(), dtype=np.uint8)
            data = pre(paths)
            image = cast(_MetaTensor, data["image"]).as_tensor()
            image_tensor = cast(torch.Tensor, image)
            arrays[f"{name}::image"] = image.numpy()
            for suffix, model in models.items():
                with torch.inference_mode():
                    logits = inferer(image_tensor[None], model)
                arrays[f"{name}::{suffix}_logits"] = cast("Float32Array", logits.numpy())
                post_input = dict(data)
                post_input["pred"] = meta_tensor(logits[0])
                post_pred = cast(_TensorWrapper, post(post_input)["pred"])
                arrays[f"{name}::{suffix}_mask"] = cast(
                    "Float32Array", post_pred.numpy().squeeze().astype(np.float32)
                )
    arrays["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
    destination = ROOT / "work/real-reference/medmlx_renal.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    savez = cast(_SavezFn, np.savez_compressed)
    with destination.open("wb") as handle:
        savez(handle, **arrays)


if __name__ == "__main__":
    main()
