"""Cross-compiler evidence and fail-closed parsing of LLVM output."""

import json
import shutil
from pathlib import Path

import pytest

from gmml.evaluation import MATRIX_CASES, compare_targets
from gmml.probes import MappingError, parse_ptx
from gmml.refinement import PASS, replay, verify
from gmml.research_cli import study_failed
from gmml.semantics import Unsupported
from gmml.spec import catalog, read

ROOT = Path("research/clang")
MATCH = {"events_equal": True, "only_nvcc": [], "only_clang": []}


def load(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("version", ["132", "133"])
def test_summary(version):
    rows = load(ROOT / version / "comparison.json")
    prior = load(Path("research/remaining/summary.json"))["cases"]
    assert set(rows) == set(prior) == set(catalog())
    for name, row in rows.items():
        assert row["input"] == read(name).digest
        assert row["states"] == sorted(prior[name]["states"])
        assert row["delta"] == MATCH
        clang, nvcc = row["clang++"], row["nvcc"]
        assert clang["hashes"]["roles.cu"] == nvcc["hashes"]["roles.cu"]
        assert clang["ptx_isa"] == "9.2"
        assert nvcc["ptx_isa"] == ("9.2" if version == "132" else "9.3")
        assert bool(clang["warnings"]) == (version == "133")


@pytest.mark.parametrize("name", [*MATRIX_CASES, "MP_shared", "RMW_compare"])
def test_compiler_replays(name):
    pytest.importorskip("z3")
    row = load(ROOT / "132/comparison.json")[name]
    pair = []
    for compiler in ("nvcc", "clang++"):
        path = ROOT / "132" / name / (compiler + ".json")
        assert replay(path)["status"] == PASS
        data = load(path)
        assert data["build"]["hashes"] == row[compiler]["hashes"]
        assert sorted(data["target"]["states"]) == row["states"]
        pair.append(data)
    assert compare_targets(*pair) == MATCH


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("MP_ar", ".ptr .align 1", ".ptr .global .align 1"),
        ("MP_ar", "%rd4+4", "%rd4+8"),
        ("MP_shared", ".shared .align 4", ".shared .align 2"),
        ("MP_shared", "%rd3, 16", "%rd3, 8"),
        ("MP_shared", "[%rd1]", "[%rd3]"),
        ("MP_shared", "cvta.shared", "cvta.global"),
        ("RMW_compare", "__local_depot0[4]", "__local_depot0[2]"),
        ("RMW_compare", "%SPL, 0", "%SPL, 4"),
        ("RMW_compare", "[%rd4], 0", "[%rd4], 1"),
        ("RMW_compare", "[%rd1]", "[%rd4]"),
    ],
)
def test_unsafe_llvm_forms(name, old, new):
    ptx = load(ROOT / "132" / name / "clang++.json")["ptx"]
    assert old in ptx
    with pytest.raises((MappingError, Unsupported)):
        parse_ptx(read(name), ptx.replace(old, new, 1))


def test_differential_compares_values():
    a = load(ROOT / "132/MP_ar/nvcc.json")
    b = load(ROOT / "132/MP_ar/clang++.json")
    b["target"]["states"]["1,0"] = b["target"]["states"].pop("1,1")
    assert compare_targets(a, b) == dict(MATCH, only_nvcc=["1,1"], only_clang=["1,0"])
    b["source_code"] += " "
    with pytest.raises(ValueError, match="different probe"):
        compare_targets(a, b)
    b["status"] = "compilation failure"
    assert compare_targets(a, b) is None


def test_matrix_errors():
    row = {
        "compiler": "clang++",
        "status": "compilation failure",
        "reason": "compiler unavailable",
    }
    report = {"compiler": {"matrix": [row]}}
    assert not study_failed(report)
    row["reason"] = "missing header"
    assert study_failed(report)


@pytest.mark.gpu
@pytest.mark.parametrize("name", MATRIX_CASES)
def test_live_compiler_pair(name, tmp_path):
    pytest.importorskip("z3")
    if not shutil.which("clang++"):
        pytest.skip("optional Clang CUDA unavailable")
    pair = [
        verify(read(name), compiler=cc, root=tmp_path) for cc in ("nvcc", "clang++")
    ]
    assert compare_targets(*pair) == MATCH
