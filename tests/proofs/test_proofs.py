"""Verify SMT-LIB2 proofs for SegResNet invariants with Z3."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_SMT2_PATH = Path(__file__).with_name("segresnet_invariants.smt2")


def test_z3_invariants_are_unsat() -> None:
    """Every negated invariant in segresnet_invariants.smt2 must be unsatisfiable."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 executable is not installed on PATH")
    expected_checks = sum(
        1
        for line in _SMT2_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() == "(check-sat)"
    )
    assert expected_checks > 0
    completed = subprocess.run(
        [z3, str(_SMT2_PATH)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, f"z3 failed: {completed.stderr or completed.stdout}"
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert lines == ["unsat"] * expected_checks
