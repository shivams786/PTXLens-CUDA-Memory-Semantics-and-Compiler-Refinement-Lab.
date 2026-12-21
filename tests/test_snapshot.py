import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("tamper", ["mutation", "duplicate", "catalog", "seed"])
def test_snapshot_rejects_relabeling(tamper, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from check_study import check_summaries

    results = json.loads((root / "research/results.json").read_text())
    evidence = json.loads((root / "research/executions.json").read_text())
    check_summaries(results, evidence)
    if tamper == "mutation":
        results["mutations"]["rows"][0]["actual"] = "equivalent"
    elif tamper == "catalog":
        results["compiler"]["rows"][0]["target"] += 1
    elif tamper == "duplicate":
        results["generated"][0] = results["generated"][1]
    else:
        results["gpu"][0]["seed"] = 43
    with pytest.raises(ValueError):
        check_summaries(results, evidence)
