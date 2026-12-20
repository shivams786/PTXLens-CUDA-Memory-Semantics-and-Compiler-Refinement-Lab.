import pytest

from gmml.compiler import generate
from gmml.oracle import formal
from gmml.pairs import CASES, check_pair, translate
from gmml.spec import read


@pytest.mark.parametrize("backend", ["cuda", "ptx"])
def test_layout(backend):
    s = read("SB_different_blocks")
    s.memory["x"].initial = 7
    s.memory["y"].initial = 9
    code = generate([s], backend, "separated", True)
    assert "row.x[32]" in code and "row.r[role]=v0" in code
    assert "7," + "0," * 31 + "9" in code
    assert "switch(role)" not in code
    assert "row.x[1]" in generate([s], backend, "adjacent", True)
    assert "MEMBAR" not in code
    with pytest.raises(ValueError):
        generate([read("SB_one_fence")], backend, "separated", True)
    with pytest.raises(ValueError):
        generate([read("MP_ar")], backend, "adjacent", True)
    with pytest.raises(ValueError):
        generate([read("MP_shared")], backend, "separated")


def test_reject_unreviewed():
    s = read("SB_relaxed")
    s.threads[0].operations[0].value = 2
    with pytest.raises(ValueError):
        translate(s)
    s = read("LB_seq_cst")
    s.ops[0].order = "relaxed"
    with pytest.raises(ValueError):
        translate(s)


@pytest.mark.parametrize("case", sorted(CASES))
def test_projection(case, tmp_path):
    if not formal()["tool"]:
        pytest.skip("Herd7 unavailable")
    result = check_pair(read(case), output=tmp_path)
    assert result["classification"] in ("allowed", "forbidden")
    assert len(result["states"]) == len(set(result["states"]))
    assert f"States {len(result['states'])}" in result["raw"].splitlines()
