"""CUDA 13.3 ABI checks independent of the production lowering."""

import subprocess

import pytest

from gmml.compiler import generate
from gmml.oracle import formal, witnesses
from gmml.pairs import translate, validate_states
from gmml.ptx_reference import enumerate_ptx, permitted
from gmml.spec import ROOT, read


@pytest.mark.parametrize("family", ["SB", "LB", "MP", "IRIW", "WRC", "RWC"])
def test_sc_mapping(family):
    spec = read(f"{family}_seq_cst")
    code = generate([spec], "ptx")
    litmus = translate(spec)
    assert code.count("fence.sc.gpu;") == len(spec.ops)
    assert litmus.count("atomic_thread_fence(memory_order_seq_cst)") == len(spec.ops)
    for kind, inst in [("load", "ld.acquire"), ("store", "st.relaxed")]:
        count = sum(o.op == kind for o in spec.ops)
        assert code.count(f"fence.sc.gpu; {inst}.gpu.global.b32") == count
    assert permitted(enumerate_ptx(spec)) == witnesses(
        spec.model_dump_json(by_alias=True)
    )


def test_thread_mapping():
    spec = read("CO_thread")
    code = generate([spec], "ptx")
    assert code.index("st.relaxed.cta.global") < code.index("ld.relaxed.cta.global")
    assert permitted(enumerate_ptx(spec)) == {(1,)}
    spec.ops[0].order = "release"
    with pytest.raises(ValueError, match="isolated"):
        generate([spec], "ptx")
    spec = read("MP_relaxed")
    spec.ops[0].scope = "thread"
    with pytest.raises(ValueError, match="isolated"):
        generate([spec], "ptx")


def test_missing_sc_fences(tmp_path):
    tool = formal()["tool"]
    if not tool:
        pytest.skip("Herd7 unavailable")
    spec = read("SB_seq_cst")
    litmus = tmp_path / "weakened.litmus"
    litmus.write_text(
        translate(spec).replace("atomic_thread_fence(memory_order_seq_cst);", "")
    )
    raw = subprocess.check_output(
        [tool, "-model", ROOT / "ptx-pairs.cat", litmus], text=True, timeout=60
    )
    with pytest.raises(ValueError, match=r"extra .*0, 0"):
        validate_states(spec, raw)


def test_displaced_fence(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent / "scripts"))
    from validate_pairs import verify_ptx

    spec = read("SB_seq_cst")
    first = "fence.sc.gpu; st.relaxed.gpu.global.b32 [x], 1;"
    second = "fence.sc.gpu; ld.acquire.gpu.global.b32 r, [y];"
    body = (
        ".version 9.3\n.visible .entry kernel_SB_seq_cstP3Row()\n"
        + (first + "\n" + second + "\n") * 2
    )
    file = tmp_path / "lab.ptx"
    file.write_text(body)
    assert len(verify_ptx(spec, tmp_path)["instructions"]) == 8
    file.write_text(
        body.replace(first, "st.relaxed.gpu.global.b32 [x], 1; fence.sc.gpu;", 1)
    )
    with pytest.raises(ValueError, match="missing adjacent"):
        verify_ptx(spec, tmp_path)
