import json
import subprocess
from pathlib import Path

import pytest

from gmml.lb_study import (
    CONFIGS,
    LOGICAL,
    compile_source,
    harness,
    models,
    program,
    summarize,
    validate_models,
)
from gmml.oracle import formal, witnesses
from gmml.runner import parse
from gmml.spec import read

DATA = Path(__file__).resolve().parents[1] / "research" / "lb"


def recorded(name):
    return json.loads((DATA / f"{name}.json").read_text())


def test_interleavings_and_controls():
    original = read("LB_dependency")
    for kind, _ in CONFIGS:
        if kind not in LOGICAL or kind == "separated":
            assert program(kind) == original
    assert witnesses(original.model_dump_json(by_alias=True)) == {(0, 0), (1, 0)}
    assert program("two_copies").ops[3].value == "r1"
    assert program("independent").ops[1].value == 1
    assert (1, 1) in witnesses(program("writer_first").model_dump_json(by_alias=True))


def test_herd_sensitivity():
    ref = recorded("models")
    validate_models(ref)
    rows = ref["cases"]["separated"]["models"]
    assert {k for k, v in rows.items() if "1,1" in v["states"]} == {
        "ptx-pairs.cat",
        "c11_orig.cat",
    }
    assert ref["cases"]["two_copies"]["models"]["c11_orig.cat"]["states"] is None


def test_live_herd(tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    data = models(tmp_path)
    validate_models(data)
    for kind in LOGICAL:
        actual = data["cases"][kind]["models"]
        assert (
            actual["ptx-pairs.cat"]["states"]
            == recorded("models")["cases"][kind]["models"]["ptx-pairs.cat"]["states"]
        )


def test_replay_counts():
    data = recorded("trials")
    h = summarize(data, recorded("models"))
    assert len(data["runs"]) == 56
    assert sum(r["valid"] for r in data["runs"]) == 14680064
    assert h["writer_first"]["1,1"] == 9046
    assert h["two_copies"] == {"0,0": 2097152}
    assert all("1,1" not in v for k, v in h.items() if k != "writer_first")


@pytest.mark.parametrize(
    "tamper",
    ["missing", "duplicate", "illegal", "projection", "build", "model", "partial"],
)
def test_reject_tampering(tamper):
    d, ref = recorded("trials"), recorded("models")
    rows = d["runs"]
    if tamper == "missing":
        rows.pop()
    elif tamper == "duplicate":
        rows[0] = rows[1]
    elif tamper == "illegal":
        rows[0]["counts"] = {"0,1": d["n"]}
    elif tamper == "projection":
        rows[-1]["kind"] = "adjacent"
    elif tamper == "build":
        d["builds"]["cuda"]["source"] = "bogus"
    elif tamper == "model":
        ref["cases"]["separated"]["models"]["sc.cat"]["states"].append("1,1")
    else:
        rows[0]["valid"] -= 1
    with pytest.raises(ValueError):
        summarize(d, ref)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["ptx", "cuda"])
def test_odd_tail(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    path = compile_source(harness(backend))
    for index, (kind, cross) in enumerate(CONFIGS):
        if kind != "long_address":
            continue
        p = subprocess.run(
            [
                path / "lab",
                str(index),
                "4099",
                "2049",
                "32" if cross else "64",
                "911",
                "512",
                "64",
                "verify",
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=60,
        )
        row = parse(p.stdout, program(kind), 4099)
        assert row["valid"] == 4099 and row["reduced_batches"] == 3
        assert set(row["counts"]) <= {"0,0", "1,0", "1,1"}
