"""Collector protocol, golden translation and exact signed fallback."""

from pathlib import Path

import pytest

from gmml.analysis import records
from gmml.pairs import translate
from gmml.runner import execute, parse
from gmml.spec import read


def test_golden_mp():
    expected = Path(__file__).with_name("golden") / "MP_ar.litmus"
    assert translate(read("MP_ar")) == expected.read_text(encoding="utf-8-sig")


def test_protocol():
    spec = read("MP_ar")
    raw = "SM 0 0\nCOLLECT 1 1 0.05\nMETA 2 0 0.001 0.4 86\nH 2 1 1"
    assert parse(raw, spec, 2)["fallback_batches"] == 1
    for bad in (
        raw.replace("0.001", "nan"),
        raw.replace("1 1 0.05", "1 -1 0.05"),
        raw + "\nSM 0 0",
        raw.replace("META", "BAD"),
        raw.replace("H 2 1", "H 2 2147483648"),
    ):
        with pytest.raises(ValueError):
            parse(bad, spec, 2)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("batch", 1.5),
        ("block", True),
        ("delay", 0.0),
        ("memory", 2.5),
        ("trials", 1.5),
        ("warmup", False),
        ("seed", True),
        ("iterations", 1.5),
        ("timeout", float("inf")),
        ("timeout", float("nan")),
    ],
)
def test_execute_rejects_invalid_numeric_parameters(option, value):
    with pytest.raises((TypeError, ValueError)):
        list(execute([read("MP_ar")], "cuda", **{option: value}))


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "ptx"])
def test_collectors(tmp_path, backend):
    programs = [read("SB_different_blocks"), read("experiments/control.yaml")]
    for mode in ("verify", "gpu"):
        runs = list(
            execute(
                programs,
                backend,
                iterations=1031,
                batch=513,
                aggregation=mode,
                output=tmp_path,
                warmup=0,
            )
        )
        assert len(runs) == 2
        binary, control = (r[1] for r in runs)
        assert binary["trials"][0]["reduced_batches"] == 3
        assert control["trials"][0]["fallback_batches"] == 3
        assert control["counts"] == {"-7,2,5,5,5,0": 1031}
        assert all(not d["alerts"] and d["valid"] == 1031 for _, d in runs)
    assert len(list(records(tmp_path))) == 4
