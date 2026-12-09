"""Header-only runtime pieces testable without NPU (runtime/cpp/tests).

SpecPolicy: cost model for batched prefill and speculative verify.
gemm_layout: host tiling of x / untiling of y for the 32-core v2 gemm.

Compiles each test with the system C++ compiler and runs
it: no NPU, no weights.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INC = ROOT / "runtime/cpp/include"


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ non disponibile")
@pytest.mark.parametrize("name", ["spec_policy", "gemm_layout"])
def test_header_only(tmp_path, name):
    src = ROOT / f"runtime/cpp/tests/test_{name}.cpp"
    exe = tmp_path / f"test_{name}"
    subprocess.run(["g++", "-std=c++17", "-O1", "-I", str(INC), str(src), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert f"{name} OK" in out.stdout
