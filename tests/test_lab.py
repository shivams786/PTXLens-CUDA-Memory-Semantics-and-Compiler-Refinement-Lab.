import json

import pytest
from typer.testing import CliRunner

from gmml.cli import app
from gmml.compiler import generate
from gmml.oracle import classify, formal, target, witnesses
from gmml.runner import execute, parse
from gmml.spec import ROOT, Spec, catalog, read


@pytest.mark.parametrize("name", catalog())
def test_examples(name):
    s = read(name)
    assert s.name == name
    assert json.loads((ROOT / "rules.json").read_text())[name] == s.digest
    assert s.candidates() is None or target(s) in s.candidates()
    assert witnesses(s.model_dump_json(by_alias=True))
    assert "kernel_" + name in generate([s], s.experiment.backend)


@pytest.mark.parametrize(
    "field,value",
    [
        ("scope", "thread"),
        ("order", "acquire"),
        ("op", "bogus"),
        ("value", "r1"),
        ("address", "bad"),
        ("value", True),
        ("value", 2**31),
        ("register", "unexpected"),
    ],
)
def test_invalid(field, value):
    d = read("SB_relaxed").model_dump(by_alias=True)
    d["threads"][0]["operations"][0][field] = value
    with pytest.raises(ValueError):
        Spec.model_validate(d)


def test_invalid_scope():
    d = read("MP_shared").model_dump(by_alias=True)
    d["experiment"]["placement"] = "different_blocks"
    with pytest.raises(ValueError):
        Spec.model_validate(d)


def test_duplicate(tmp_path):
    p = tmp_path / "test.yaml"
    p.write_text("name: a\nname: b\n")
    with pytest.raises(ValueError, match="duplicate"):
        read(p)


def test_backend():
    s = read("RMW_add")
    s.ops[0].order = "seq_cst"
    with pytest.raises(ValueError, match="SC PTX RMW"):
        generate([s], "ptx")
    with pytest.raises(ValueError):
        generate([read("SB_membar")], "cuda")
    assert "ld.acquire.gpu.global.b32" in generate([read("MP_ar")], "ptx")
    assert "memory_order_acquire" in generate([read("MP_ar")], "cuda")


@pytest.mark.parametrize(
    "name,backend,expected",
    [
        ("SB_relaxed", "cuda", "allowed"),
        ("SB_seq_cst", "cuda", "forbidden"),
        ("MP_ar", "ptx", "forbidden"),
        ("LB_relaxed", "cuda", "unknown"),
        ("CO_rr", "cuda", "forbidden"),
        ("MP_seq_cst", "ptx", "forbidden"),
    ],
)
def test_oracle(name, backend, expected):
    s = read(name)
    assert classify(s, backend, target(s))["classification"] == expected


def test_spoof():
    s = read("MP_ar")
    for o in s.ops:
        o.order = "relaxed"
    assert classify(s, "cuda", (1, 0))["classification"] == "unknown"


def test_formal(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    assert formal()["tool"] is None
    monkeypatch.setenv("PATH", "/usr/bin")
    assert formal()["classification"] == "unsupported"


def test_hist():
    raw = "SM 1 1\nMETA 2 0 0.1 1 86\nH 2 1 1"
    assert parse(raw, read("SB_relaxed"), 2)["valid"] == 2
    with pytest.raises(ValueError):
        parse(raw, read("SB_relaxed"), 3)


@pytest.mark.parametrize(
    "args",
    [
        ["describe", "SB_relaxed"],
        ["list-tests"],
        ["formal", "MP_ar"],
        ["validate", str(catalog()["SB_relaxed"])],
    ],
)
def test_cli(args):
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 0, r.exception


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "ptx"])
def test_gpu(tmp_path, backend):
    from gmml.analysis import records

    s = read("MP_ar")
    f, d = next(
        execute([s], backend, iterations=1025, batch=128, trials=2, output=tmp_path)
    )
    assert not d["alerts"]
    assert next(records(f))["valid"] == 2050
