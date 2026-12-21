import json
from collections import Counter
from pathlib import Path

import pytest

from gmml.lb_semantics import cuda_candidates, interleavings, ptx_candidates
from gmml.lb_study import TARGET
from gmml.oracle import classify, formal
from gmml.spec import read
from scripts.audit_lb import CONTROLS, litmus, perturb, validate

DATA = Path(__file__).resolve().parents[1] / "research"


def load():
    return (
        json.loads((DATA / "lb/disagreement.json").read_text()),
        json.loads((DATA / "remaining/LB_dependency.json").read_text()),
    )


def test_derivations():
    for rows in (cuda_candidates(), ptx_candidates()):
        assert Counter(r["tuple"] for r in rows) == {"0,0": 2, "1,0": 1, "1,1": 1}
    p = next(r for r in ptx_candidates() if r["tuple"] == "1,1")
    assert p["support"] == ["AB", "BC", "DA"]
    assert p["causal"] == ["AB", "BD", "CD", "DB"]
    # Only C,D,A,B puts D before A while preserving both role orders.
    assert {r["order"]: r["tuple"] for r in interleavings()} == {
        "ABCD": "0,0",
        "ACBD": "0,0",
        "ACDB": "0,0",
        "CABD": "0,0",
        "CADB": "0,0",
        "CDAB": "1,0",
    }


@pytest.mark.parametrize("backend", ["cuda", "ptx"])
def test_reviewed_rule(backend):
    s = read(TARGET)
    for pair in ((0, 0), (1, 0), (1, 1)):
        assert classify(s, backend, pair)["classification"] == "allowed"
    for pair in ((0, 1), (1, 2), (1, -1)):
        assert classify(s, backend, pair)["classification"] == "forbidden"
    s.ops[3].value = "r1"
    assert classify(s, backend, (1, 1))["classification"] == "unknown"


def test_archived_diagnostics():
    validate(*load())


@pytest.mark.parametrize(
    "field", ["graph", "source", "raw", "baseline", "missing", "certificate"]
)
def test_tampered_diagnostics(field):
    r, p = load()
    if field == "graph":
        p["target"]["states"]["1,1"]["dependencies"].append([2, 3])
    elif field == "source":
        p["source_code"] = p["source_code"].replace("store(1,", "store(v1,")
    elif field == "raw":
        d = r["diagnostics"]["separated"]
        d["rc11_skip"] = d["local_strict"]
    elif field == "baseline":
        r["baseline"]["cases"]["separated"]["models"]["rc11.cat"]["states"].append(
            "1,1"
        )
    elif field == "missing":
        del r["diagnostics"]["writer_first"]
    else:
        r["derivation"]["cuda"].pop()
    with pytest.raises(ValueError):
        validate(r, p)


def test_live_diagnostics(tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    for kind in CONTROLS:
        (tmp_path / f"{kind}.litmus").write_text(litmus(kind))
    r, p = load()
    r["diagnostics"] = perturb(tmp_path)
    validate(r, p)
