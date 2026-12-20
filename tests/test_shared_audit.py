"""Synthetic audit failures and independent checks of the concurrent control."""

import pytest

from gmml.compiler import generate
from gmml.oracle import formal, witnesses
from gmml.pairs import check_pair, translate
from gmml.ptx_reference import enumerate_ptx, permitted
from gmml.spec import ROOT, read

CONTROL = ROOT.parent / "experiments/MP_shared_rmw.yaml"


def test_shared_mapping():
    original = read("MP_shared")
    control = read(CONTROL)
    code = generate([control], "ptx")
    assert code.count("__shared__ __align__(16)") == 2
    assert code.count("atom.release.cta.shared.exch.b32") == 2
    assert code.count("atom.acquire.cta.shared.add.u32") == 2
    measured = code.split("__global__ void kernel_MP_shared_rmw(", 1)[1].split(
        "const std::vector<Config>", 1
    )[0]
    assert measured.count("__syncthreads()") == 1 and "__syncwarp" not in measured
    assert "atomicAdd(" not in measured
    assert code.index("check(cudaDeviceSynchronize())") < code.index("collectRows<<<")
    assert "ld.acquire.cta.shared" in generate([original], "ptx")
    assert "fetch_add(0,cuda::memory_order_acquire)" in generate([control], "cuda")
    states = permitted(enumerate_ptx(control))
    assert states == {(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1)}
    assert states == witnesses(control.model_dump_json(by_alias=True))
    assert {v[2:] for v in states} == permitted(enumerate_ptx(original))
    control.ops[-1].value = 1
    with pytest.raises(ValueError):
        translate(control)
    with pytest.raises(ValueError):
        enumerate_ptx(control)


def test_shared_herd(tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    result = check_pair(read(CONTROL), output=tmp_path)
    assert result["states"] == ["0,0,0,0", "0,0,0,1", "0,0,1,1"]
    assert result["classification"] == "forbidden"


def test_shared_report(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent / "scripts"))
    from shared_audit import inspect_run

    spec = read(CONTROL)
    output = "SM 0 0\nMETA 1 0 0.1 1 86\nH 1 0 0 1 1"
    clean = "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
    warn = "RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)"
    error = "RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)"
    assert inspect_run("racecheck", spec, 1, output, clean, 0)["clean"]
    for log, status in [(clean, 9), (warn, 0), (error, 9)]:
        assert not inspect_run("racecheck", spec, 1, output, log, status)["clean"]
    for bad in ("", clean + "\n" + clean):
        with pytest.raises(ValueError):
            inspect_run("racecheck", spec, 1, output, bad, 0)
    with pytest.raises(ValueError):
        inspect_run("racecheck", spec, 1, output[:-1] + "0", clean, 0)
