"""gemv and gemm share the resident weight buffers: they are built together.

Runs without NPU or IRON: the compiler entry points of tools/build_kernels.py
are replaced by fakes that write the artifacts and record the qblk they saw.
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kernel_format as kf  # noqa: E402

GEMV18 = {"qblk": 18, "core": "v4"}
GEMM18 = {"qblk": 18}


def _touch(out: Path, name: str, fmt: dict | None) -> None:
    (out / f"{name}.xclbin").write_bytes(b"x")
    (out / f"{name}.insts").write_bytes(b"i")
    if fmt is not None:
        kf.write_format(out, name, fmt)


# --- plan_pair: one decision for gemv and gemm -------------------------------

def test_missing_pair_is_built(tmp_path):
    assert kf.plan_pair(tmp_path, 64, 64, 16, GEMV18, GEMM18, force=False, with_gemm=True)


def test_current_pair_is_reused(tmp_path):
    _touch(tmp_path, "gemv_64x64", GEMV18)
    _touch(tmp_path, "gemm_64x64_b16", GEMM18)
    assert not kf.plan_pair(tmp_path, 64, 64, 16, GEMV18, GEMM18, force=False, with_gemm=True)
    assert kf.plan_pair(tmp_path, 64, 64, 16, GEMV18, GEMM18, force=True, with_gemm=True)


def test_stale_gemm_rebuilds_the_pair(tmp_path):
    _touch(tmp_path, "gemv_64x64", GEMV18)
    _touch(tmp_path, "gemm_64x64_b16", {"qblk": 20})
    assert kf.plan_pair(tmp_path, 64, 64, 16, GEMV18, GEMM18, force=False, with_gemm=True)


def test_unknown_format_is_rebuilt(tmp_path):
    # Artifacts from before the sidecars existed: format unknown, never reused.
    _touch(tmp_path, "gemv_64x64", None)
    _touch(tmp_path, "gemm_64x64_b16", None)
    assert kf.plan_pair(tmp_path, 64, 64, 16, GEMV18, GEMM18, force=False, with_gemm=True)


def test_failed_compile_is_not_reused(tmp_path):
    _touch(tmp_path, "gemv_64x64", {})   # sidecar left empty by an interrupted compile
    assert kf.plan_pair(tmp_path, 64, 64, 16, GEMV18, GEMM18, force=False, with_gemm=False)


# --- manifest check ----------------------------------------------------------

def _gemv(N, K, qblk=None):
    e = {"kind": "gemv", "N": N, "K": K}
    if qblk is not None:
        e["qblk"] = qblk
    return e


def _gemm(N, K, qblk=None, B=16):
    e = {"kind": "gemm", "B": B, "N": N, "K": K}
    if qblk is not None:
        e["qblk"] = qblk
    return e


def test_check_accepts_pairs_and_mixed_shapes():
    m = {"kernels": [_gemv(64, 64, 18), _gemm(64, 64, 18),
                     _gemv(32, 32), _gemm(32, 32),            # another model, 20 by default
                     {"kind": "ffn_fused", "H": 8, "I": 32}]}
    assert kf.check_manifest(m) == []


def test_check_rejects_gemm_with_other_format_than_its_gemv():
    errs = kf.check_manifest({"kernels": [_gemv(64, 64, 18), _gemm(64, 64)]})
    assert len(errs) == 1 and "gemm_64x64_b16" in errs[0]


def test_check_rejects_gemm_without_gemv():
    errs = kf.check_manifest({"kernels": [_gemm(64, 64, 18)]})
    assert len(errs) == 1 and "no gemv" in errs[0]


def test_check_rejects_manifest_that_lies_about_the_artifact(tmp_path):
    _touch(tmp_path, "gemv_64x64", {"qblk": 20, "core": "legacy"})
    _touch(tmp_path, "gemm_64x64_b16", {"qblk": 20})
    m = {"kernels": [_gemv(64, 64, 18), _gemm(64, 64, 18)]}
    assert len(kf.check_manifest(m, tmp_path)) == 2


def test_cli(tmp_path, capsys):
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"kernels": [_gemv(64, 64, 18), _gemm(64, 64, 18)]}))
    assert kf.main([str(p)]) == 0
    p.write_text(json.dumps({"kernels": [_gemv(64, 64, 18), _gemm(64, 64, 20)]}))
    assert kf.main([str(p)]) == 1
    assert "ERROR" in capsys.readouterr().err


def test_drop_unpaired_gemm():
    entries = [_gemv(64, 64, 18), _gemm(64, 64), _gemv(32, 32), _gemm(32, 32)]
    assert kf.drop_unpaired_gemm(entries) == ["gemm_64x64_b16"]
    assert [kf.artifact_name(e) for e in entries] == ["gemv_64x64", "gemv_32x32", "gemm_32x32_b16"]


# --- build_kernels.py end to end, with fake compilers ------------------------

@pytest.fixture
def bk(monkeypatch):
    """Import tools/build_kernels.py with the IRON compilers replaced by fakes."""
    compiled = []

    class FakeDesign:
        def __init__(self, kind):
            self.kind = kind

        def specialize(self, **kw):
            design = self

            class Spec:
                def compile(self, xclbin_path=None, inst_path=None):
                    import os
                    qblk = int(os.environ.get("ALVEARE_GEMV_QBLK", "20"))
                    compiled.append((design.kind, kw.get("N"), kw.get("K"), qblk))
                    Path(xclbin_path).write_bytes(b"x")
                    Path(inst_path).write_bytes(b"i")
            return Spec()

    def fake_run(cmd, env=None, **_kw):
        args = dict(zip(cmd[2::2], cmd[3::2]))
        compiled.append(("gemm", int(args["-N"]), int(args["-K"]), int(env["ALVEARE_GEMM_QBLK"])))
        Path(args["--xclbin-path"]).write_bytes(b"x")
        Path(args["--insts-path"]).write_bytes(b"i")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    fakes = {
        "kernels.gemv_q.gemv_q": types.SimpleNamespace(gemv_q_npu=FakeDesign("gemv")),
        "kernels.gemm_q.gemm_q": types.SimpleNamespace(gemm_q_npu=FakeDesign("gemm")),
        "kernels.gemm_q.gemm_ws": types.SimpleNamespace(gemm_ws_npu=FakeDesign("gemm_ws")),
        "kernels.ffn_fused.ffn_fused": types.SimpleNamespace(ffn_fused_npu=FakeDesign("ffn")),
        "aie": types.ModuleType("aie"),
        "aie.iron": types.SimpleNamespace(set_current_device=lambda *_a, **_k: None),
        "aie.iron.device": types.SimpleNamespace(from_name=lambda *_a, **_k: None),
    }
    for name, mod in fakes.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("ALVEARE_GEMV_QBLK", raising=False)
    monkeypatch.delenv("ALVEARE_GEMV_SRC", raising=False)
    monkeypatch.delenv("ALVEARE_GEMV_RUNTIME_N", raising=False)
    spec = importlib.util.spec_from_file_location("build_kernels_under_test",
                                                  ROOT / "tools" / "build_kernels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    mod.compiled = compiled
    return mod


def _weights(tmp_path) -> Path:
    w = tmp_path / "weights"
    w.mkdir()
    (w / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1}))
    # logical (N=64, K=64) -> packed (64, 64/32*20)
    np.save(w / "blk.0.attn_q.weight_packed.npy", np.zeros((64, 40), np.uint8))
    return w


def _run(bk, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["build_kernels.py", *args])
    bk.main()


def _manifest(out):
    return {kf.artifact_name(e): e for e in json.loads((out / "manifest.json").read_text())["kernels"]}


def test_old_build_is_recompiled_as_a_pair(bk, monkeypatch, tmp_path):
    w, out = _weights(tmp_path), tmp_path / "build"
    out.mkdir()
    # A build from before the v4 kernels: 20-byte blocks, no sidecars.
    _touch(out, "gemv_64x64", None)
    _touch(out, "gemm_64x64_b16", None)

    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    assert sorted(bk.compiled) == [("gemm", 64, 64, 18), ("gemv", 64, 64, 18)]
    m = _manifest(out)
    assert m["gemv_64x64"]["qblk"] == m["gemm_64x64_b16"]["qblk"] == 18

    bk.compiled.clear()
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    assert bk.compiled == []          # same format: reused


def test_format_change_rebuilds_both(bk, monkeypatch, tmp_path):
    w, out = _weights(tmp_path), tmp_path / "build"
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    bk.compiled.clear()
    monkeypatch.setenv("ALVEARE_GEMV_QBLK", "20")
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    assert sorted(bk.compiled) == [("gemm", 64, 64, 20), ("gemv", 64, 64, 20)]


def test_no_gemm_drops_the_gemm_left_in_the_old_format(bk, monkeypatch, tmp_path):
    w, out = _weights(tmp_path), tmp_path / "build"
    monkeypatch.setenv("ALVEARE_GEMV_QBLK", "20")
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    bk.compiled.clear()
    monkeypatch.setenv("ALVEARE_GEMV_QBLK", "18")
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out), "--no-gemm")
    assert bk.compiled == [("gemv", 64, 64, 18)]
    m = _manifest(out)
    assert "gemm_64x64_b16" not in m and m["gemv_64x64"]["qblk"] == 18
    assert kf.main([str(out / "manifest.json")]) == 0


def _weights_512(tmp_path) -> Path:
    w = tmp_path / "weights512"
    w.mkdir()
    (w / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 1}))
    # logical (N=512, K=64): N is a multiple of 32 cores x m=16 -> v2 gemm
    np.save(w / "blk.0.attn_q.weight_packed.npy", np.zeros((512, 40), np.uint8))
    return w


def test_gemm_v2_layout_is_recorded_and_old_gemm_rebuilt(bk, monkeypatch, tmp_path):
    w, out = _weights_512(tmp_path), tmp_path / "build"
    out.mkdir()
    # A gemm from before v2 (8 cores, plain layout) next to a current gemv.
    _touch(out, "gemv_512x64", bk.gemv_format())
    _touch(out, "gemm_512x64_b16", {"qblk": 18})

    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    assert sorted(c[0] for c in bk.compiled) == ["gemm", "gemv"]   # rebuilt as a pair
    e = _manifest(out)["gemm_512x64_b16"]
    assert e["layout"] == "v2" and e["m"] == 16 and e["n_cores"] == 32
    assert kf.read_format(out, "gemm_512x64_b16") == {"qblk": 18, "layout": "v2"}

    bk.compiled.clear()
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    assert bk.compiled == []
    assert _manifest(out)["gemm_512x64_b16"]["layout"] == "v2"   # kept on reuse


def test_small_shapes_keep_the_plain_gemm(bk, monkeypatch, tmp_path):
    w, out = _weights(tmp_path), tmp_path / "build"
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    e = _manifest(out)["gemm_64x64_b16"]
    assert "layout" not in e
    assert kf.read_format(out, "gemm_64x64_b16") == {"qblk": 18}


def test_rebuild_drops_the_stale_prj_objects(bk, monkeypatch, tmp_path):
    # IRON skips compiling a core program whose .o is already in <name>.prj:
    # a rebuild must not link the object left there by the previous source.
    w, out = _weights(tmp_path), tmp_path / "build"
    out.mkdir()
    for name in ("gemv_64x64", "gemm_64x64_b16"):
        _touch(out, name, None)
        prj = out / f"{name}.prj"
        prj.mkdir()
        (prj / "stale_core.o").write_bytes(b"old")
    _run(bk, monkeypatch, "--weights-dir", str(w), "--out", str(out))
    assert sorted(c[0] for c in bk.compiled) == ["gemm", "gemv"]
    assert not (out / "gemv_64x64.prj" / "stale_core.o").exists()
    assert not (out / "gemm_64x64_b16.prj" / "stale_core.o").exists()
