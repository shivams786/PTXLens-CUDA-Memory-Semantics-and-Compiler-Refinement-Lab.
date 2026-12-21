"""Audit the archived study without a CUDA runtime. No shell execution."""

import json
import tempfile
from collections import Counter
from pathlib import Path

from gmml.adaptive import summarize
from gmml.probes import save
from gmml.ptx_reference import enumerate_ptx, permitted
from gmml.refinement import PASS, VIOLATION, replay
from gmml.runner import key
from gmml.spec import catalog, read


def check_summaries(results, evidence):
    """Compare table rows with their own bundle before reporting aggregate counts."""
    catalog_rows = results["compiler"]["rows"]
    if (
        len(catalog_rows) != len(catalog())
        or {r["name"] for r in catalog_rows} != set(catalog())
        or set(evidence["catalog"]) != set(catalog())
        or Counter(r["status"] for r in catalog_rows) != results["compiler"]["counts"]
    ):
        raise ValueError("catalog summary mismatch")
    for row in catalog_rows:
        result = evidence["catalog"][row["name"]]
        if (
            result["spec"] != read(row["name"]).model_dump(by_alias=True)
            or result["status"] != row["status"]
            or (
                row["status"] == PASS
                and any(
                    len(result[k]["states"]) != row[k] for k in ("source", "target")
                )
            )
        ):
            raise ValueError("catalog identity or state count mismatch")
    mutations = results["mutations"]
    names = set()
    labels = {
        PASS: "equivalent",
        VIOLATION: "violation",
        "unsupported target semantics": "unsupported",
        "incomplete operation mapping": "mapping",
    }
    for row in mutations["rows"]:
        k = row["name"] + "-" + row["mutation"]
        probe = evidence["mutants"][k]
        if (
            k in names
            or not row["synthetic"]
            or probe["synthetic"] != row["mutation"]
            or probe["spec"] != evidence["catalog"][row["name"]]["spec"]
            or labels.get(probe["status"]) != row["actual"]
            or probe.get("extra", []) != row["extra"]
        ):
            raise ValueError("mutation evidence mismatch")
        names.add(k)
    if (
        names != set(evidence["mutants"])
        or Counter(r["actual"] for r in mutations["rows"]) != mutations["counts"]
        or [r for r in mutations["rows"] if r["actual"] != r["expected"]]
        != mutations["mismatches"]
    ):
        raise ValueError("mutation summary mismatch")
    if (
        len({r["name"] for r in results["generated"]}) != 8
        or set(evidence["generated"]) != {r["name"] for r in results["generated"]}
        or {r["seed"] for r in results["gpu"]} != {42, 43, 44}
    ):
        raise ValueError("missing or duplicate cohort member")


def check(root=Path("research")):
    results = json.loads((root / "results.json").read_text())
    evidence = json.loads((root / "executions.json").read_text())
    check_summaries(results, evidence)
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
            or record["status"] != PASS
            or obs["status"] != PASS
            or obs["valid"] != 100000
            or obs["invalid"]
            or obs["unexpected"]
            or sorted(record["source"]["states"]) != obs["allowed"]
            or any(type(n) != int or n <= 0 for n in obs["counts"].values())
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
