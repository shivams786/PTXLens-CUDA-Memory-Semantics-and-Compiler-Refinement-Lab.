"""Catalog boundaries and independent replay of the remaining five mappings."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from gmml.oracle import formal
from gmml.pairs import check_pair, translate, validate_states
from gmml.refinement import PASS, VIOLATION, bundle, mutate_ptx, replay, verify
from gmml.semantics import SPECIAL
from gmml.spec import ROOT, catalog, read

pytest.importorskip("z3")
DATA = Path(__file__).resolve().parents[1] / "research" / "remaining"
EXPECTED = {
    "CO_thread": {"1"},
    "MP_shared": {"0,0", "0,1", "1,1"},
    "LB_dependency": {"0,0", "1,0", "1,1"},
    "SB_membar": {"0,1", "1,0", "1,1"},
    "RMW_red": {"0", "1"},
}


def artifact(name):
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.mark.parametrize("name", EXPECTED)
def test_boundaries(name):
    r = artifact(name)
    assert replay(DATA / f"{name}.json")["status"] == PASS
    assert r["spec"] == read(name).model_dump(by_alias=True)
    assert r["schema"] == 3 and SPECIAL[name] in r["assumptions"]
    assert set(r["target"]["states"]) == set(r["source"]["states"]) == EXPECTED[name]
    changed = read(name)
    changed.memory["x"].initial = 2
    assert verify(changed, r["ptx"])["status"] == "unsupported source semantics"


@pytest.mark.parametrize("name", EXPECTED)
def test_herd_live(name, tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    assert set(check_pair(read(name), output=tmp_path)["states"]) == EXPECTED[name]


@pytest.mark.gpu
@pytest.mark.parametrize("name", EXPECTED)
def test_recompile(name, tmp_path):
    r = verify(read(name), root=tmp_path)
    assert r["status"] == PASS
    assert set(r["target"]["states"]) == EXPECTED[name]


def test_events():
    assert artifact("CO_thread")["source"]["events"][0]["scope"] == "thread"
    assert artifact("CO_thread")["target"]["events"][0]["scope"] == "block"
    assert artifact("LB_dependency")["target"]["states"]["1,1"]["dependencies"] == [
        [0, 1]
    ]
    red = artifact("RMW_red")
    assert red["source"]["events"][0]["kind"] == "fetch_add"
    assert red["projection"] == ["r0"] and "atom.add." in red["ptx"]
    assert "fence.sc.gpu" in artifact("SB_membar")["ptx"]


@pytest.mark.parametrize(
    "name,old,new",
    [
        ("LB_dependency", "[%rd2],%r1;", "[%rd2],%r2;"),
        ("MP_shared", "16;", "4;"),
        ("MP_shared", "cvta.shared", "cvta.global"),
        ("MP_shared", "release.cta.b32", "release.cta.global.b32"),
        ("MP_shared", "words[]", "other[]"),
        ("RMW_red", "atom.add.", "atom.exch."),
        ("RMW_red", "%r2, 1;", "%r2, 2;"),
        ("SB_membar", "sm_86", "sm_60"),
    ],
)
def test_reject_bad_mapping(name, old, new):
    p = artifact(name)["ptx"]
    assert old in p
    assert verify(read(name), p.replace(old, new, 1))["status"] in {
        "incomplete operation mapping",
        "unsupported target semantics",
    }


@pytest.mark.parametrize(
    "name,mutation,extra,control",
    [
        ("MP_shared", "lose-release", "1,0", "MP_relaxed"),
        ("SB_membar", "drop-sc", "0,0", "SB_relaxed"),
    ],
)
def test_relaxed_controls(name, mutation, extra, control, tmp_path):
    r = verify(
        read(name), mutate_ptx(artifact(name)["ptx"], mutation), synthetic=mutation
    )
    assert r["status"] == VIOLATION and r["extra"] == [extra]
    assert (
        sorted(r["target"]["states"]) == artifact("summary")["cases"][control]["states"]
    )
    bundle(tmp_path, r)
    assert replay(tmp_path)["replayed"]


def test_archive():
    d = artifact("summary")
    assert set(d["cases"]) == set(catalog())
    assert d["cat"] == sha256((ROOT / "ptx-pairs.cat").read_bytes()).hexdigest()
    for name, row in d["cases"].items():
        s = read(name)
        assert row["spec_sha256"] == s.digest
        assert row["litmus_sha256"] == sha256(translate(s).encode()).hexdigest()
        assert row["states"] == validate_states(s, row["raw"])[1]
        if name in EXPECTED:
            assert set(row["states"]) == EXPECTED[name]
            assert row["ptx_sha256"] == artifact(name)["ptx_sha256"]


def test_gpu_archive():
    from scripts.validate_remaining import variant

    rows = artifact("remaining-gpu")
    expected = {
        (n, b, p)
        for n in EXPECTED
        for b in ("cuda", "ptx")
        for p in ("same_block", "different_blocks", "different_warps")
        if p == "same_block"
        or (n != "CO_thread" and (n != "MP_shared" or p != "different_blocks"))
    }
    assert len(rows) == len(expected) == 24
    assert {(r["case"], r["backend"], r["placement"]) for r in rows} == expected
    for row in rows:
        s = variant(row["case"], row["backend"], row["placement"])
        assert s.name == row["name"] and s.digest == row["sha256"]
        counts = Counter()
        assert len(row["trials"]) == 2
        for trial in row["trials"]:
            assert trial["reduced_batches"] + trial["fallback_batches"] == 4
            assert sum(trial["counts"].values()) == 100000
            for k, v in trial["counts"].items():
                if row["case"] == "RMW_red" and row["backend"] == "cuda":
                    assert k.startswith("0,")
                    k = k[2:]
                counts[k] += v
        assert (
            counts == row["counts"] and row["valid"] == sum(counts.values()) == 200000
        )
        assert set(counts) <= EXPECTED[row["case"]]
