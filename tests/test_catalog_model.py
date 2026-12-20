"""Independent hand-derived register sets, including all original cases."""

from itertools import product

import pytest

from gmml.pairs import CASES, translate
from gmml.ptx_reference import enumerate_ptx, permitted
from gmml.runner import compatible
from gmml.spec import catalog, read


def test_coverage():
    assert len(CASES) == 51
    assert CASES == set(catalog()) == {s.name for s in compatible("ptx")}


def expected(name):
    family, variant = name.split("_", 1)
    if family in ("RMW", "CO"):
        return {
            "CO_thread": {"1"},
            "CO_rr": {"00", "01", "11"},
            "CO_ww": {"00", "01", "02", "11", "12", "22"},
            "CO_rw": {"00", "01", "20"},
            "RMW_compare": {"01", "20"},
            "RMW_exchange": {"01", "20"},
            "RMW_add": {"01", "10"},
            "RMW_red": {"0", "1"},
            "RMW_release_sequence": {
                "000",
                "001",
                "010",
                "011",
                "100",
                "101",
                "111",
                "121",
            },
        }[name]
    width = {"IRIW": 4, "RWC": 3, "WRC": 3}.get(family, 2)
    all_states = {"".join(bits) for bits in product("01", repeat=width)}
    if family == "MP" and variant not in (
        "relaxed",
        "same_warp",
        "different_blocks",
        "different_warps",
    ):
        return all_states - {"10"}
    if family == "SB" and variant in ("fences", "membar", "seq_cst"):
        return all_states - {"00"}
    if family == "LB":
        if variant == "dependency":
            return all_states - {"01"}
        if variant in ("ar", "fences", "seq_cst"):
            return all_states - {"11"}
    if family == "IRIW" and variant in ("fences", "seq_cst"):
        return all_states - {"1010"}
    if family == "WRC" and variant != "relaxed":
        return all_states - {"110"}
    if family == "RWC" and variant in ("fences", "seq_cst"):
        return all_states - {"100"}
    return all_states


@pytest.mark.parametrize("name", sorted(CASES))
def test_reviewed_outcomes(name):
    s = read(name)
    states = permitted(enumerate_ptx(s))
    assert {"".join(map(str, row)) for row in states} == expected(name)


def test_translation_special_cases():
    assert "memory_order_acq_rel" in translate(read("MP_release_fence"))
    assert translate(read("SB_membar")).count("memory_order_seq_cst") == 2
    assert "atomic_store_explicit(y, r0," in translate(read("LB_dependency"))
    assert "int r1 = *expected1;" in translate(read("RMW_compare"))
    assert "int discard = atomic_fetch_add_explicit" in translate(read("RMW_red"))
