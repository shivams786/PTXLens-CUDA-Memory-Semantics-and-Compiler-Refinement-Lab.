"""Synthetic parser checks. Live device evidence comes from the matrix script."""

from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import reproduce_racecheck

    return reproduce_racecheck


def test_reproducer_inputs(probe):
    cases = dict(probe.sources())
    assert set(cases) == {"cuda", "ptx", "relaxed", "weak", "ordered"}
    assert "cuda::thread_scope_block" in cases["cuda"]
    assert "st.release.cta.shared.b32" in cases["ptx"]
    assert "ld.acquire.cta.shared.b32" in cases["ptx"]
    assert cases["relaxed"].replace(".relaxed.cta.", ".weak.") == cases["weak"]
    assert (
        cases["ordered"].replace(
            "    __syncthreads();\n    if (threadIdx.x == reader)",
            "    if (threadIdx.x == reader)",
        )
        == cases["weak"]
    )


def test_whole_instruction(probe):
    code = "Function : probe\n/*0000*/ NOP; /* 0x0000000000000011 */\n"
    with pytest.raises(ValueError):
        probe.encoding(code)
    code += " /* 0x0000000000000022 */"
    assert probe.encoding(code) != probe.encoding(code.replace("22", "23"))
    assert probe.encoding(code) != probe.encoding(code.replace("11", "12"))


def test_diagnostic(probe):
    output = "reader=32 value=1\n"
    raw = "".join(
        f"Potential RAW hazard detected at __shared__ {i:#x}\nWrite Thread (0,0,0)\nRead Thread (32,0,0)\n"
        for i in range(4)
    )
    summary = "RACECHECK SUMMARY: 4 hazards displayed (4 errors, 0 warnings)"
    assert probe.diagnose(raw + summary, 9, output, 32)["errors"] == 4
    for log in (
        raw,
        summary,
        raw + summary * 2,
        raw.replace("0x2", "0x7") + summary,
        raw.replace("32,", "2,") + summary,
    ):
        with pytest.raises(ValueError):
            probe.diagnose(log, 9, output, 32)
    with pytest.raises(ValueError):
        probe.diagnose(raw + summary, 0, output, 32)
    clean = "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
    assert probe.diagnose(clean, 0, output, 32)["exit"] == 0
