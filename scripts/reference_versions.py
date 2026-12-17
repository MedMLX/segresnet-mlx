"""Check the generating environment and stamp fresh outputs with its MONAI revision."""

import json
from importlib import import_module
from pathlib import Path
from typing import cast

import torch


def reference_versions() -> dict[str, str]:
    """Use the same reference pin as the fixture reader."""
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/upstream_reference.json"
    pins = cast(dict[str, object], json.loads(path.read_text()))
    monai = import_module("monai")
    versions = {
        "monai_version": str(monai.__version__),
        "monai_revision": str(monai.__revision_id__),
    }
    if any(pins[k] != v for k, v in versions.items()) or not torch.__version__.startswith("2.14."):
        raise ValueError(f"Use the pinned MONAI {pins['monai_version']} and Torch 2.14")
    return versions
