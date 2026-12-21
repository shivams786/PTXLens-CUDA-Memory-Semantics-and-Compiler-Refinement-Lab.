import json

import pytest

from gmml.oracle import witnesses
from gmml.probes import MappingError, parse_ptx, render
from gmml.ptx_reference import enumerate_ptx, permitted
from gmml.refinement import PASS, VIOLATION, bundle, mutate_ptx, replay, verify
from gmml.research_db import export, record
from gmml.semantics import Unsupported, solve, source
from gmml.spec import catalog, read

pytest.importorskip("z3")


def mp():
    header = ".version 9.3\n.target sm_86\n.address_size 64\n"
    for i in range(2):
        params = ", ".join(f".param .u64 role{i}_param_{k}" for k in range(3))
        header += (
            f".visible .entry role{i}({params})"
            + "{\n.reg .b32 %r<4>;\n.reg .b64 %rd<4>;\n"
        )
        for j in range(3):
            header += f"ld.param.u64 %rd{j}, [role{i}_param_{j}];\n"
        header += (
            "mov.u32 %r1,1;st.release.gpu.b32 [%rd0],%r1;st.release.gpu.b32 [%rd1],%r1;"
            if not i
            else "ld.acquire.gpu.b32 %r1,[%rd1];ld.acquire.gpu.b32 %r2,[%rd0];st.global.u32 [%rd2],%r1;st.global.u32 [%rd2+4],%r2;"
        )
        header += "ret;}\n"
    return header


def test_supported():
    accepted = []
    for name in catalog():
        s = read(name)
        try:
            events = source(s)
        except ValueError:
            continue
        accepted.append(name)
        outcomes = {
            tuple(map(int, v.split(","))) for v in solve(s, events, "cuda")["states"]
        }
        assert outcomes == permitted(enumerate_ptx(s)), name
        assert witnesses(s.model_dump_json(by_alias=True)) <= outcomes
    assert len(accepted) == 51


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("lose-release", VIOLATION),
        ("lose-acquire", VIOLATION),
        ("erase-store", "incomplete operation mapping"),
        ("bad-barrier", "unsupported target semantics"),
        ("stronger-scope", PASS),
    ],
)
def test_counterexamples(tmp_path, mutation, expected):
    s = read("MP_ar")
    r = verify(s, mutate_ptx(mp(), mutation), synthetic=mutation)
    assert r["status"] == expected
    if expected == VIOLATION:
        assert r["extra"] == ["1,0"] and r["exclusion"]["result"] == "unsat"
        bundle(tmp_path, r)
        assert replay(tmp_path)["replayed"]
        r["source"]["states"].clear()
        (tmp_path / "bundle.json").write_text(json.dumps(r))
        with pytest.raises(ValueError):
            replay(tmp_path)


@pytest.mark.parametrize(
    "old,new",
    [
        ("%rd2+4", "%rd2"),
        ("ld.acquire", "@%p1 ld.acquire"),
        ("ret;", "bra L; ret;"),
        ("mov.u32", "add.u32"),
        ("st.release", "atom.release"),
        ("ret;", "ret; ret;"),
        ("%rd0],%r1", "%rd1],%r1"),
        (".version 9.3", ".version 8.4"),
    ],
)
def test_closed(old, new):
    with pytest.raises((MappingError, Unsupported)):
        parse_ptx(read("MP_ar"), mp().replace(old, new))


def test_scope():
    r = verify(read("MP_cross_release"), mutate_ptx(mp(), "narrow"))
    assert r["status"] == "unsupported target semantics"
    assert verify(read("MP_shared"), mp())["status"] == "incomplete operation mapping"
    assert verify(read("RMW_add"), mp())["status"] == "incomplete operation mapping"
    assert "role0" in render(read("MP_ar"))


def test_store(tmp_path):
    db = tmp_path / "research.sqlite"
    record(db, "trial", "1", {"count": 1})
    record(db, "trial", "1", {"count": 2})
    assert export(db, "trial") == {"1": {"count": 2}}


@pytest.mark.gpu
def test_compiled_role(tmp_path):
    from gmml.investigate import synthetic, triage

    s = read("MP_ar")
    clean = verify(s, root=tmp_path)
    assert clean["status"] == PASS
    assert verify(s, root=tmp_path)["build"]["cached"]
    bad = synthetic(s, "lose-acquire", clean)
    assert triage(bad)["category"] == "synthetic defect"


@pytest.mark.parametrize("field", ["sidecar", "hb", "sc", "exclusion"])
def test_evidence_integrity(tmp_path, field):
    r = verify(
        read("MP_ar"), mutate_ptx(mp(), "lose-release"), synthetic="lose-release"
    )
    if field == "hb":
        r["source"]["states"]["1,1"]["hb"] = []
    if field == "sc":
        r["target"]["states"]["1,0"]["sc"] = [0]
    if field == "exclusion":
        r["exclusion"]["core"] = []
    bundle(tmp_path, r)
    if field == "sidecar":
        (tmp_path / "roles.ptx").write_text(mp())
    with pytest.raises(ValueError):
        replay(tmp_path)


def test_timeout(monkeypatch):
    from gmml import refinement

    def timeout(*args):
        raise TimeoutError("deadline")

    monkeypatch.setattr(refinement, "solve", timeout)
    assert verify(read("MP_ar"), mp())["status"] == "solver timeout"


def test_study_gate():
    from gmml.research_cli import study_failed

    assert study_failed({"generated": [{"status": PASS, "unexpected": ["1,0"]}]})
    assert study_failed({"compiler": {"metamorphic": [{"status": "candidate"}]}})
    assert not study_failed({"generated": [{"status": PASS, "unexpected": []}]})


def test_research_cli(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from gmml.cli import app

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    for args in [
        ["generate-programs", "--count", "10"],
        ["fuzz", "--strategy", "random", "--budget", "12"],
        ["coverage"],
        ["mutate", "SB_relaxed"],
    ]:
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.exception
        assert json.loads(result.stdout)
    import yaml

    changed = read("MP_shared")
    changed.memory["x"].initial = 2
    path = tmp_path / "unreviewed.yaml"
    path.write_text(yaml.safe_dump(changed.model_dump(by_alias=True)))
    assert runner.invoke(app, ["verify", str(path)]).exit_code == 2


def test_formal_reducer(tmp_path, monkeypatch):
    from gmml import investigate

    s = investigate.padded()
    original = {
        "spec": s.model_dump(by_alias=True),
        "extra": ["1,0,1"],
        "projection": s.regs,
        "synthetic": "lose-release",
        "status": VIOLATION,
    }

    def changed(spec, mutation):
        return {
            **original,
            "projection": spec.regs,
            "extra": original["extra"]
            if spec.digest == s.digest
            else [",".join("8" for _ in spec.regs)],
        }

    monkeypatch.setattr(investigate, "synthetic", changed)
    result = investigate.minimize(original, tmp_path)
    assert result["before"] == result["after"]
    assert not any(r["accepted"] for r in result["attempts"])
