"""Audit the archived study without a CUDA runtime. No shell execution."""

import json
import tempfile
from pathlib import Path

from gmml.adaptive import summarize
from gmml.probes import save
from gmml.ptx_reference import enumerate_ptx, permitted
from gmml.refinement import PASS, VIOLATION, replay
from gmml.runner import key
from gmml.spec import read


def check(root=Path("research")):
    results = json.loads((root / "results.json").read_text())
    evidence = json.loads((root / "executions.json").read_text())
    checked = 0
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "bundle.json"
        for group in ("catalog", "mutants", "generated"):
            for name, r in evidence[group].items():
                if r["status"] not in (PASS, VIOLATION):
                    continue
                save(path, r)
                replay(path)
                if group == "catalog":
                    ref = {key(t) for t in permitted(enumerate_ptx(read(name)))}
                    if ref != set(r["target"]["states"]):
                        raise ValueError(name)
                checked += 1
    for obs in results["generated"]:
        record = evidence["generated"][obs["name"]]
        if (
            record["spec"] != obs["spec"]
            or set(obs["counts"]) - set(record["source"]["states"])
            or sum(obs["counts"].values()) != obs["valid"]
        ):
            raise ValueError("generated observation mismatch")
    for pair in results["gpu"]:
        rows = evidence["campaigns"][str(pair["seed"])]["rows"]
        if (
            len(rows) != 12
            or any(sum(r["counts"].values()) != 100000 for r in rows)
            or summarize(rows) != pair["summary"]
        ):
            raise ValueError("device trial summary mismatch")
    if (
        checked != 61
        or len(evidence["mutants"]) != 16
        or len(results["generated"]) != 8
        or len(results["gpu"]) != 3
    ):
        raise ValueError("incomplete snapshot")
    print(
        checked,
        "completed evidence bundles replayed. Hardware summaries checked offline.",
    )


if __name__ == "__main__":
    check()
