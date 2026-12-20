"""Audit the complete, separate collector verification campaign."""

import argparse
import json
from collections import Counter
from pathlib import Path

from gmml.analysis import records
from gmml.pairs import check_pair
from gmml.runner import compatible


def audit(folder, out):
    specs = {(s.name, b): s for b in ("cuda", "ptx") for s in compatible(b)}
    totals = Counter()
    seen = set()
    for file in sorted(folder.glob("*.json")):
        d = next(records(file))
        case = (d["name"], d["backend"])
        s = specs[case]
        if (
            case in seen
            or s.digest != d["sha256"]
            or d["alerts"]
            or d["aggregation"] != "verify"
            or not file.with_suffix(".csv").is_file()
        ):
            raise ValueError(f"unexpected experiment {file}")
        seen.add(case)
        if d["backend"] == "ptx":
            result = check_pair(s, record=d, output=out / "formal")
            if result["classification"] == "unsupported" or result["alert"]:
                raise ValueError(f"Herd comparison failed for {file}")
            totals["formal_states"] += len(result["states"])
        totals[d["backend"]] += 1
        for t in d["trials"]:
            totals.update(
                valid=t["valid"],
                reduced_batches=t["reduced_batches"],
                fallback_batches=t["fallback_batches"],
                trials=1,
            )
    if specs.keys() - seen:
        raise ValueError(f"missing cases {specs.keys() - seen}")
    (out / "audit.json").write_text(json.dumps(totals, indent=2) + "\n")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/acceptance"))
    args = parser.parse_args()
    print(audit(args.folder, args.out))
