"""Adversarial checks. All injected observations are synthetic."""

import subprocess

import pytest
from typer.testing import CliRunner

from gmml import cli, pairs
from gmml.compiler import binary_hash, compile_specs
from gmml.oracle import classify, formal
from gmml.spec import read


@pytest.mark.parametrize("backend", ["cuda", "ptx"])
def test_impossible_reads(backend):
    for name, values in [
        ("SB_relaxed", (2, 1)),
        ("RMW_add", (2, 0)),
        ("CO_ww", (1, 0)),
    ]:
        assert classify(read(name), backend, values)["classification"] == "forbidden"
    # Reading a register-derived value or an increment must still work.
    assert (
        classify(read("LB_dependency"), backend, (1, 1))["classification"] == "allowed"
    )
    assert classify(read("RMW_add"), backend, (1, 0))["classification"] == "allowed"


def test_live_formal_alert(tmp_path, monkeypatch):
    if not formal()["tool"]:
        pytest.skip("needs Herd7")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "test.json"
    path.touch()
    d = {
        "backend": "ptx",
        "sha256": read("MP_ar").digest,
        "counts": {"1,0": 1},
        "valid": 1,
    }
    monkeypatch.setattr(cli, "records", lambda p: iter([d]))
    result = CliRunner().invoke(
        cli.app, ["formal", "MP_ar", "--catalog", "--result", str(path)]
    )
    assert result.exit_code == 2 and '"alert": true' in result.stdout


def test_requested_model_unavailable(monkeypatch):
    monkeypatch.setattr(
        pairs, "formal", lambda: {"tool": None, "classification": "unsupported"}
    )
    assert CliRunner().invoke(cli.app, ["formal", "MP_ar", "--catalog"]).exit_code == 2


@pytest.mark.gpu
def test_runtime_guards_and_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    specs = [read("MP_ar")]
    build = compile_specs(specs, "cuda")
    (build / "lab").write_bytes(b"deliberate corruption")
    assert compile_specs(specs, "cuda") == build
    assert binary_hash(build) == (build / "lab.sha256").read_text().strip()
    for idx, arg in [
        (1, "-1"),
        (1, str(2**64 - 1)),
        (2, "1oops"),
        (3, str(2**32 + 128)),
        (6, "4097"),
    ]:
        args = ["0", "1", "1", "128", "1", "0", "1"]
        args[idx] = arg
        result = subprocess.run(
            [build / "lab", *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 1
        assert "invalid unsigned" in result.stderr or "unsafe launch" in result.stderr
