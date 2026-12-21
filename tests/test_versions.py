"""Independent catalog checks plus off-catalog edge cases."""

import json
from pathlib import Path

import pytest

from gmml.oracle import formal
from gmml.pairs import check_pair
from gmml.refinement import PASS, VIOLATION, replay, verify
from gmml.semantics import solve, source
from gmml.spec import read

pytest.importorskip("z3")
DATA = Path(__file__).resolve().parents[1] / "research" / "versions"
CASES = (
    "CO_ww",
    "CO_rw",
    "RMW_add",
    "RMW_compare",
    "RMW_exchange",
    "RMW_release_sequence",
)


def evidence(name):
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.mark.parametrize("name", CASES)
def test_compiled_evidence(name):
    data = evidence(name)
    assert data["spec"] == read(name).model_dump(by_alias=True)
    assert replay(DATA / f"{name}.json")["status"] == PASS
    assert data["schema"] == 2
    assert set(data["source"]["states"]) == set(data["target"]["states"])


@pytest.mark.parametrize("name", CASES)
def test_live_herd(name, tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    h = check_pair(read(name), output=tmp_path)
    assert set(h["states"]) == set(evidence(name)["target"]["states"])


def test_weakened_release():
    r = replay(DATA / "negative.json")
    assert r["status"] == VIOLATION
    assert r["extra"] == ["1,1,0", "1,2,0"]
    assert [1, 3] in evidence("RMW_release_sequence")["source"]["states"]["1,2,1"]["sw"]


def outcomes(s, model="cuda"):
    return solve(s, source(s), model)["states"]


def test_equal_value_versions():
    s = read("CO_ww")
    s.threads[0].operations[1].value = 0
    assert set(outcomes(s)) == {"0,0", "0,1", "1,1", "1,0"}
    assert [1, 3] in outcomes(s)["1,0"]["rf"]


def test_independent_writers():
    s = read("CO_ww")
    t = s.threads[0].model_copy(deep=True)
    t.id = 2
    t.operations = [s.threads[0].operations.pop()]
    s.threads.append(t)
    assert set(outcomes(s)) == {"0,0", "0,1", "0,2", "1,1", "2,2", "1,2", "2,1"}


def test_add_wrap():
    s = read("RMW_add")
    s.memory["x"].initial = 2147483647
    assert set(outcomes(s)) == {"2147483647,-2147483648", "-2147483648,2147483647"}


def test_cas_conditional():
    s = read("RMW_compare")
    s.memory["x"].initial = -5
    for o in s.ops:
        o.expected = -5
    a, b = outcomes(s), outcomes(s, "ptx")
    assert set(a) == set(b) == {"-5,1", "2,-5"}
    assert a["-5,1"]["writes"] == {"0": 1}
    assert b["-5,1"]["writes"] == {"0": 1, "1": 1}
    s.memory["x"].initial = 8
    assert outcomes(s)["8,8"]["writes"] == {}


@pytest.mark.parametrize(
    "old,new",
    [
        ("atom.cas", "atom.exch"),
        ("gpu.b32", "gpu.u32"),
        ("%r2,%r3;", "%r3,%r2;"),
        ("%r2,%r3;", "%r9,%r3;"),
        ("st.global.u32", "mov.u32 %r1, 3; st.global.u32"),
    ],
)
def test_bad_cas_mapping(old, new):
    p = evidence("RMW_compare")["ptx"]
    assert old in p
    assert (
        verify(read("RMW_compare"), p.replace(old, new, 1))["status"]
        == "incomplete operation mapping"
    )


@pytest.mark.parametrize("field", ["positions", "rf", "writes"])
def test_reject_forgery(field, tmp_path):
    r = evidence("RMW_add")
    r["source"]["states"]["0,1"][field].clear()
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="invalid versioned graph"):
        replay(path)


@pytest.mark.gpu
def test_live_compiler(tmp_path):
    r = verify(read("RMW_compare"), root=tmp_path)
    assert r["status"] == PASS
    assert set(r["target"]["states"]) == {"0,1", "2,0"}


def test_archived_comparison():
    from collections import Counter
    from hashlib import sha256
    from itertools import product

    from gmml.pairs import herd_states, translate, validate_states
    from gmml.runner import key
    from gmml.spec import ROOT, Spec, catalog

    d = json.loads((DATA / "summary.json").read_text())
    assert sha256((ROOT / "ptx-pairs.cat").read_bytes()).hexdigest() == d["cat"]
    assert set(catalog()) - set(d["cases"]) == {
        "MP_shared",
        "CO_thread",
        "RMW_red",
        "SB_membar",
        "LB_dependency",
    }
    for name, row in d["cases"].items():
        s = read(name)
        assert s.digest == row["spec_sha256"]
        assert sha256(translate(s).encode()).hexdigest() == row["litmus_sha256"]
        assert sorted(validate_states(s, row["raw"])[1]) == row["states"]
        if name in CASES:
            r = evidence(name)
            assert row["ptx_sha256"] == r["ptx_sha256"]
            assert row["states"] == sorted(r["target"]["states"])
    neg = d["cases"]["RMW_release_sequence"]
    assert sorted(
        map(key, herd_states(neg["weakened_raw"], read("RMW_release_sequence")))
    ) == sorted(evidence("negative")["target"]["states"])
    assert neg["weakened_extra"] == evidence("negative")["extra"]
    expected = product(
        CASES, ("cuda", "ptx"), ("same_block", "different_warps", "different_blocks")
    )
    assert Counter(
        (r["name"], r["backend"], r["placement"]) for r in d["gpu"]
    ) == Counter(expected)
    for run in d["gpu"]:
        spec = read(run["name"]).model_dump(by_alias=True)
        spec["experiment"]["placement"] = run["placement"]
        assert Spec.model_validate(spec).digest == run["sha256"]
        assert set(run["counts"]) <= set(d["cases"][run["name"]]["states"])
        assert run["valid"] == sum(run["counts"].values()) == 200000
        assert len(run["trials"]) == 2
        counts = Counter()
        for trial in run["trials"]:
            assert sum(trial["counts"].values()) == 100000
            assert trial["reduced_batches"] + trial["fallback_batches"] == 4
            counts.update(trial["counts"])
        assert counts == run["counts"]
