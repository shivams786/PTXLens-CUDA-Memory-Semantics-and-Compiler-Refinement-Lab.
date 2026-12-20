"""Check raw trials and CSV independently of stored frequencies, then summarize."""

import csv
import json
from collections import Counter
from pathlib import Path

from gmml.analysis import harness, records
from gmml.oracle import target
from gmml.runner import key
from gmml.spec import Spec


def audit(file):
    d = next(records(file))
    s = Spec.model_validate(d["spec"])
    wanted = key(target(s))
    with file.with_suffix(".csv").open(newline="") as f:
        exported = {r["outcome"]: int(r["count"]) for r in csv.DictReader(f)}
    counts = Counter()
    hits = []
    for trial in d["trials"]:
        counts.update(trial["counts"])
        hits.append(trial["counts"].get(wanted, 0))
    if counts != Counter(exported) or sum(hits) != d["counts"].get(wanted, 0):
        raise ValueError(f"histogram disagreement in {file}")
    if d["name"] == "SB_fenced_blocks" and sum(hits):
        raise ValueError(f"review fenced outcome in {file}")
    return [
        file.parent.name,
        d["name"],
        d["backend"],
        harness(d),
        wanted,
        sum(hits),
        d["valid"],
        json.dumps(hits),
        str(file),
    ]


def main():
    rows = [
        audit(f)
        for group in ("probe", "replication", "adjacent")
        for f in sorted((Path("results") / group).glob("*.json"))
    ]
    if not rows:
        raise ValueError("no SB probes")
    Path("reports").mkdir(exist_ok=True)
    with Path("reports/sb-audit.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "campaign",
                "case",
                "backend",
                "harness",
                "target",
                "hits",
                "valid",
                "trial_hits",
                "record",
            ]
        )
        w.writerows(rows)
    print(len(rows), "records", sum(r[6] for r in rows), "valid")
    for row in rows:
        if row[5]:
            print(row[:-1])


if __name__ == "__main__":
    main()
