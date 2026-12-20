"""Synthetic runner protocol fixtures, never used as measurements."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from gmml import runner
from gmml.analysis import records
from gmml.cli import app
from gmml.spec import read


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    (tmp_path / "lab").write_bytes(b"test fixture")
    (tmp_path / "commands.jsonl").write_text('["fixture",[]]')
    monkeypatch.setattr(runner, "compile_specs", lambda *a: tmp_path)
    monkeypatch.setattr(runner, "capture", lambda *a: "test")

    def run(*args, **kwargs):
        return SimpleNamespace(
            returncode=0,
            stdout="SM 0 0\\nMETA 2 0 1 1 86\\nH 2 1 0".replace("\\n", "\n"),
        )

    # Keep this fake local to the lab. Matplotlib probes fonts via subprocess.
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=run))
    return runner.execute([read("MP_ar")], "cuda", iterations=2, output=tmp_path)


def test_alert(runtime):
    file, d = next(runtime)
    assert d["alerts"] == ["1,0"]
    assert file.with_suffix(".diagnostic.md").exists()
    assert CliRunner().invoke(app, ["regression", str(file)]).exit_code == 2
    d["trials"][0]["counts"] = {"1,1": 2}
    file.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="totals"):
        list(records(file))


def test_timeout(runtime, tmp_path, monkeypatch):
    def fail(*a, **kw):
        raise TimeoutError("test timeout")

    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(TimeoutError):
        next(runtime)
    d = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert d["incomplete"] == 2 and d["status"] == "failed"


def test_control():
    from gmml.oracle import target, witnesses

    s = read("experiments/control.yaml")
    assert witnesses(s.model_dump_json(by_alias=True)) == {target(s)}


@pytest.mark.parametrize(
    "field", ["frequency", "alerts", "seconds", "oracle", "csv", "batches"]
)
def test_reject_inconsistent_export(runtime, field):
    path, record = next(runtime)
    assert next(records(path))["valid"] == 2
    if field == "frequency":
        record[field]["1,0"] = 0.25
    elif field == "alerts":
        record[field] = []
    elif field == "seconds":
        record[field] += 1
    elif field == "oracle":
        record[field]["1,0"]["outcome"] = [1, 1]
    elif field == "batches":
        record["aggregation"] = "gpu"
    else:
        csv = path.with_suffix(".csv")
        csv.write_text(csv.read_text().replace("forbidden", "allowed"))
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        next(records(path))


def test_report_formats(runtime, tmp_path):
    pytest.importorskip("matplotlib")
    from gmml.analysis import report

    path, _ = next(runtime)
    out = tmp_path / "report"
    assert report(path, out).exists()
    for figure in ("rates", "pairs", "decisions", "comparisons", "rare-convergence"):
        for ext in ("svg", "png"):
            assert (out / f"{figure}.{ext}").stat().st_size > 1000


def test_regression_evidence(runtime, tmp_path):
    path, _ = next(runtime)
    out = tmp_path / "comparison.csv"
    result = CliRunner().invoke(app, ["regression", str(path), "--out", str(out)])
    assert result.exit_code == 2
    assert "forbidden,forbidden" in out.read_text()


def test_stored_label_cannot_mask_violation(runtime):
    path, d = next(runtime)
    d["oracle"]["1,0"]["classification"] = "allowed"
    d["alerts"] = []
    path.write_text(json.dumps(d))
    csv = path.with_suffix(".csv")
    csv.write_text(csv.read_text().replace("forbidden", "allowed"))
    with pytest.raises(ValueError, match="classification"):
        next(records(path))
    result = CliRunner().invoke(app, ["regression", str(path)])
    assert result.exit_code == 2 and "1 classification changes" in result.stdout


def test_mislabelled_aggregation(runtime):
    path, d = next(runtime)
    d["aggregation"] = "verify"
    d["trials"][0]["reduced_batches"] = 1
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="command"):
        next(records(path))
