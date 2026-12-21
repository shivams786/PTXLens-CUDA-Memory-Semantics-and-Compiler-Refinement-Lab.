"""Select a deterministic, bounded, compiler-eligible sample before observation."""

from pathlib import Path

from .generation import generate
from .probes import save
from .refinement import PASS, bundle, verify
from .runner import execute
from .semantics import source
from .versions import needs_versions


def sample(count=8, seed=42):
    accepted = []
    for s in generate(10000, seed):
        try:
            source(s)
        except ValueError:
            continue
        # Preserve the published single-writer cohort across model extensions.
        if needs_versions(s):
            continue
        if sum(o.op == "store" for o in s.ops) < 2:
            continue
        accepted.append(s)
        if len(accepted) == count:
            return accepted
    raise ValueError("sample budget exhausted")


def study(folder: Path, seed=42):
    rows = []
    specs = []
    for s in sample(seed=seed):
        result = verify(s)
        bundle(folder / s.name, result)
        if result["status"] == PASS:
            specs.append(s)
        rows.append(
            {
                "name": s.name,
                "status": result["status"],
                "spec": result["spec"],
                "allowed": sorted(result.get("source", {}).get("states", {})),
            }
        )
    if specs:
        for _, data in execute(
            specs,
            "cuda",
            iterations=50000,
            trials=2,
            batch=16384,
            aggregation="verify",
            delay=200,
            output=folder / "private",
        ):
            row = next(r for r in rows if r["name"] == data["name"])
            row.update(
                valid=data["valid"],
                seconds=data["seconds"],
                counts=data["counts"],
                unexpected=sorted(set(data["counts"]) - set(row["allowed"])),
                invalid=data["invalid"],
            )
    save(folder / "generated.json", rows)
    return rows
