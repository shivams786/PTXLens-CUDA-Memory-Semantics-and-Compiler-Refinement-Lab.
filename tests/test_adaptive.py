"""Synthetic portable campaign fixtures."""

from pathlib import Path

import pytest

from gmml import adaptive as a


def test_resume_compare(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "_device", lambda: {"model": "fixture"})
    calls = []

    def measure(folder, plan, n, device):
        calls.append(plan)
        if len(calls) == 3:
            raise KeyboardInterrupt
        digest = a._hash(b"fixture")
        for ext in ("ptx", "sass"):
            (folder / f"{digest}.{ext}").write_bytes(b"fixture")
        counts = {"0,1": n} if plan["arm"] != 3 else {"0,0": 1, "1,1": n - 1}
        return {
            "artifacts": {"ptx": digest, "sass": digest},
            "counts": counts,
            "seconds": 1.0,
            "different_sm": 0,
        }

    monkeypatch.setattr(a, "_measure", measure)
    with pytest.raises(KeyboardInterrupt):
        a.run(tmp_path, 4, 8, 7)
    assert len(a.load(tmp_path)["rows"]) == 2
    d = a.run(tmp_path, 4, 8, 7)
    assert len(calls) == 17
    assert a.run(tmp_path, 4, 8, 7) == d and len(calls) == 17
    assert a.compare(tmp_path, tmp_path / "campaign.json")["matched_launch_pairs"] == 16
    assert d["summary"]["fixed"]["hits"] == 2
    assert d["summary"]["adaptive"]["hits"] > 2
    assert d["summary"]["adaptive"]["valid"] == 56
    assert d["summary"]["adaptive"]["first_hit_seconds"] <= 4
    with pytest.raises(ValueError, match="resume"):
        a.run(tmp_path, 5, 8, 7)
    next(tmp_path.glob("*.ptx")).write_bytes(b"different")
    with pytest.raises(ValueError, match="artifact"):
        a.load(tmp_path)


def test_limits():
    with pytest.raises(ValueError, match="budget"):
        a.run(Path("."), 0, 1001, 1)
    r = a.summarize([{"policy": "fixed", "counts": {"0,1": 3}, "seconds": 1}])
    assert r["fixed"]["first_hit_seconds"] is None
    assert r["fixed"]["trial_sd"] is None
