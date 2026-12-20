import json

import pytest

from gmml.compiler import generate as emit
from gmml.generation import (
    canonical,
    check_transforms,
    features,
    fuzz,
    generate,
    transformations,
)
from gmml.spec import Spec, read


def test_stable_distinct():
    specs = list(generate(130, 32, max_ops=8))
    assert len({canonical(s) for s in specs}) == 130
    assert specs == list(generate(130, 32, max_ops=8))
    assert specs[0] != next(generate(1, 33, max_ops=8))
    assert any(s.shared for s in specs)
    assert any(isinstance(o.value, str) for s in specs for o in s.ops)
    assert any(o.op == "cas" for s in specs for o in s.ops)
    for s in specs:
        assert 2 <= len(s.regs) <= 8
        assert all(any(o.op == "load" for o in t.operations) for t in s.threads)
        assert s == Spec.model_validate_json(s.model_dump_json(by_alias=True))
    assert emit(specs, "cuda").count("__global__ void kernel_G_") == 130


@pytest.mark.parametrize(
    "args", [(0, 42), (2, 42, 5), (2, 42, 2, 9), (2, 42, 2, 2, 60)]
)
def test_generation_bounds(args):
    with pytest.raises(ValueError):
        next(generate(*args))


def test_canonical():
    s = read("LB_dependency")
    for _, changed, relation, projection in transformations(s):
        assert (canonical(changed) == canonical(s)) == (relation == "equivalent")
        assert sorted(projection) == list(range(len(s.regs)))
    altered = s.model_copy(deep=True)
    altered.ops[1].value = 0
    assert canonical(altered) != canonical(s)
    assert any(f.startswith("data:") for f in features(s))


def test_transformations():
    for name in (
        "SB_relaxed",
        "MP_ar",
        "RMW_add",
        "RMW_compare",
        "WRC_ar",
        "MP_shared",
    ):
        rows = check_transforms(read(name))
        assert all(row["status"] == "pass" for row in rows)
    assert any(
        row["status"] == "inapplicable" for row in check_transforms(read("RMW_red"))
    )


@pytest.mark.parametrize(
    "strategy", ["fixed", "random", "grammar", "semantic-coverage"]
)
def test_fuzz(strategy):
    d = fuzz(strategy, 65, 10)
    assert d == json.loads(json.dumps(fuzz(strategy, 65, 10)))
    assert d["coverage"] == len(d["features"]) == d["growth"][-1]
    assert sorted(d["growth"]) == d["growth"]
    assert d["duplicates"] + d["unique"] == 65
    assert (d["mutations"] > 0) == (strategy == "semantic-coverage")
    corpus = [Spec.model_validate(row) for row in d["corpus"]]
    assert set.union(*(features(s) for s in corpus)) == set(d["features"])


def test_unknown_strategy():
    with pytest.raises(ValueError):
        fuzz("unsound", 5, 42)
