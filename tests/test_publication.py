"""Offline checks for an installed catalog and an empty experiment directory."""

import subprocess
import sys
from pathlib import Path

from gmml.spec import ROOT, catalog


def test_module_cli_and_resources(tmp_path):
    output = subprocess.check_output(
        [sys.executable, "-m", "gmml", "list-tests"], cwd=tmp_path, text=True
    )
    assert set(output.splitlines()) == set(catalog())
    assert all(
        (ROOT / f).is_file() for f in ("runtime.cu", "rules.json", "ptx-pairs.cat")
    )


def test_history_is_optional(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from validate_pairs import sample_groups

    history, fresh, warps = (tmp_path / n for n in ("results", "fresh", "warps"))
    assert sample_groups(history, fresh, warps) == [("fresh", fresh)]
    history.mkdir()
    assert sample_groups(history, fresh, warps) == [("fresh", fresh)]
    (history / "experiment.json").touch()
    warps.mkdir()
    assert sample_groups(history, fresh, warps) == [
        ("historical", history),
        ("fresh", fresh),
        ("warps", warps),
    ]
