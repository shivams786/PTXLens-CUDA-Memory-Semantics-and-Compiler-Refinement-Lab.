import subprocess
from itertools import product

import pytest

from gmml.oracle import formal
from gmml.pairs import check_pair, herd_states, translate, validate_states
from gmml.ptx_reference import enumerate_ptx, permitted
from gmml.spec import ROOT, read


@pytest.mark.parametrize(
    "name,excluded",
    [
        ("SB_fences", (0, 0)),
        ("MP_ar", (1, 0)),
        ("MP_relaxed", None),
        ("SB_relaxed", None),
    ],
)
def test_by_structure(name, excluded):
    s = read(name)
    s.name = "Unlabeled"
    s.outcome_of_interest = {"r0": 1, "r1": 1}
    decisions = enumerate_ptx(s)
    assert permitted(decisions) == set(product((0, 1), repeat=2)) - {excluded}
    if name == "SB_fences":
        assert len(decisions[(0, 0)]) == 2
        assert len({entry["rejection"] for entry in decisions[(0, 0)]}) == 2
        assert sum(c["rejection"] is None for c in decisions[(0, 1)]) == 1


def test_reject_outside_reference():
    s = read("SB_relaxed")
    s.memory["y"].initial = 7
    with pytest.raises(ValueError):
        enumerate_ptx(s)
    s = read("CO_thread")
    s.threads[0].operations.reverse()
    with pytest.raises(ValueError):
        enumerate_ptx(s)


def test_exact_rows():
    s = read("MP_ar")
    raw = "States 1\n1:r1=0; 1:r0=1;\nOk\n"
    assert herd_states(raw, s) == {(1, 0)}
    for bad in [
        raw.replace("1:r1", "0:r1"),
        raw.replace("States 1", "States 2"),
        raw + raw,
    ]:
        with pytest.raises(ValueError):
            herd_states(bad, s)


@pytest.mark.parametrize(
    "name,old,new,unexpected",
    [
        ("MP_ar", "irreflexive (causal ; fr) as NoStale", "", "(1, 0)"),
        ("SB_fences", "po | sync | scorder", "po | sync", "(0, 0)"),
        ("IRIW_fences", "base | (obs ; base)", "base", "(1, 0, 1, 0)"),
        ("RMW_release_sequence", "let obs = rf+", "let obs = rf", "(1, 2, 0)"),
        ("MP_paired", "SC | ACQ_REL", "SC", "(1, 0)"),
        (
            "WRC_transitive",
            "(po | sync | scorder)+",
            "(po | sync | scorder)",
            "(1, 1, 0)",
        ),
    ],
)
def test_live_rule_removal(name, old, new, unexpected, tmp_path):
    tool = formal()["tool"]
    if not tool:
        pytest.skip("Herd7 unavailable")
    s = read(name)
    cat = tmp_path / "mutated.cat"
    lit = tmp_path / "test.litmus"
    source = (ROOT / "ptx-pairs.cat").read_text()
    assert old in source
    cat.write_text(source.replace(old, new))
    lit.write_text(translate(s))
    raw = subprocess.check_output([tool, "-model", cat, lit], text=True, timeout=30)
    with pytest.raises(ValueError, match="PTX disagreement") as error:
        validate_states(s, raw)
    assert unexpected in str(error.value)


def test_live_record_non_target(tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    s = read("SB_relaxed")
    record = {"backend": "ptx", "sha256": s.digest, "valid": 1, "counts": {"2,1": 1}}
    result = check_pair(s, record, tmp_path)
    assert (
        result["hits"] == 0 and result["alert"] and result["unexpected"] == {"2,1": 1}
    )


def test_equal_cardinality_is_insufficient():
    raw = "States 3\n1:r0=0; 1:r1=0;\n1:r0=1; 1:r1=0;\n1:r0=1; 1:r1=1;\nNo\n"
    with pytest.raises(ValueError, match="PTX disagreement"):
        validate_states(read("MP_ar"), raw)


def test_live_swapped_condition(tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    s = read("SB_relaxed")
    raw = check_pair(s, output=tmp_path)["raw"]
    wrong = raw.replace("Condition exists (0:r0=0", "Condition exists (0:r0=1")
    with pytest.raises(ValueError, match="condition disagrees"):
        validate_states(s, wrong)
