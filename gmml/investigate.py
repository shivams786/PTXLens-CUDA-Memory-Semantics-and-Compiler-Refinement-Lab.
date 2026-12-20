"""Synthetic controls, structural reduction and targeted MP synthesis."""

import time
from collections import Counter
from pathlib import Path

from .generation import canonical
from .oracle import target
from .probes import digest, save
from .refinement import PASS, VIOLATION, bundle, mutate_ptx, verify
from .runner import key
from .semantics import Unsupported, solve, source
from .spec import Spec, read


def triage(result):
    s = Spec.model_validate(result["spec"])
    status = result["status"]
    category = (
        "synthetic defect"
        if result.get("synthetic")
        else {
            PASS: "no discrepancy",
            VIOLATION: "potential compiler defect",
            "incomplete operation mapping": "mapping defect",
            "unsupported source semantics": "unsupported configuration",
            "unsupported target semantics": "unsupported configuration",
            "model applicability failure": "model defect",
        }.get(status, "unresolved anomaly")
    )
    if status == PASS:
        category = "no discrepancy"
    signature = [
        canonical(s),
        result.get("extra"),
        result.get("synthetic"),
        result.get("ptx_sha256"),
        status,
    ]
    return {
        "category": category,
        "cluster": digest(repr(signature).encode()),
        "confirmed": False,
        "status": status,
        "reason": result.get("reason"),
        "extra": result.get("extra", []),
        "checks": [
            "Rebuild with pinned compiler and compare PTX hashes",
            "Inspect address, observation and scope correspondence",
            "Replay model independently and inspect initialization and lifetime",
            "Compare instrumented and native placement and scheduling before hardware attribution",
        ],
    }


def synthetic(s, mutation, baseline=None):
    if baseline is None:
        baseline = verify(s)
    if baseline["status"] != PASS:
        raise Unsupported("requires passing reference probe")
    return verify(s, mutate_ptx(baseline["ptx"], mutation), synthetic=mutation)


def mutation_suite(folder: Path):
    cases = {
        "MP_ar": {
            "lose-acquire": "violation",
            "lose-release": "violation",
            "erase-store": "mapping",
            "stronger-scope": "equivalent",
            "bad-barrier": "unsupported",
        },
        "MP_cross_release": {
            "narrow": "unsupported",
            "lose-acquire": "violation",
            "lose-release": "violation",
        },
        "SB_fences": {"drop-sc": "violation"},
        "IRIW_fences": {"drop-sc": "violation"},
        "WRC_ar": {"lose-release": "violation", "lose-acquire": "violation"},
        "SB_ar": {"lose-release": "equivalent", "lose-acquire": "equivalent"},
        "LB_ar": {"lose-release": "violation", "lose-acquire": "violation"},
    }
    labels = {
        PASS: "equivalent",
        VIOLATION: "violation",
        "incomplete operation mapping": "mapping",
        "unsupported target semantics": "unsupported",
    }
    rows = []
    for name, mutants in cases.items():
        s = read(name)
        clean = verify(s)
        for mutation, expected in mutants.items():
            start = time.monotonic()
            r = synthetic(s, mutation, clean)
            actual = labels.get(r["status"], r["status"])
            row = {
                "name": name,
                "mutation": mutation,
                "synthetic": True,
                "expected": expected,
                "actual": actual,
                "seconds": time.monotonic() - start,
                "extra": r.get("extra", []),
                "baseline_changed_text": clean["ptx"] != r["ptx"],
            }
            rows.append(row)
            bundle(folder / (name + "-" + mutation), r)
    report = {
        "rows": rows,
        "counts": dict(Counter(r["actual"] for r in rows)),
        "mismatches": [r for r in rows if r["expected"] != r["actual"]],
    }
    save(folder / "mutations.json", report)
    return report


def reductions(s):
    for t in s.threads:
        for j in [-1, *range(len(t.operations))]:
            d = s.model_dump(by_alias=True)
            if j == -1:
                del d["threads"][t.id]
            else:
                del d["threads"][t.id]["operations"][j]
            regs = set()
            used = set()
            for i, th in enumerate(d["threads"]):
                th["id"] = i
                for op in th["operations"]:
                    regs.add(op["register"])
                    used.add(op["address"])
            d["memory"] = {a: m for a, m in d["memory"].items() if a in used}
            d["outcome_of_interest"] = {
                a: v for a, v in d["outcome_of_interest"].items() if a in regs
            }
            try:
                yield (
                    f"role {t.id} " + ("whole" if j == -1 else f"operation {j}"),
                    Spec.model_validate(d),
                )
            except ValueError:
                continue


def minimize(original, folder: Path, budget=20):
    """Regenerate and recompile each proposal. Never run an injected artifact."""
    if not 1 <= budget <= 100:
        raise ValueError("invalid reduction budget")
    mutation = original.get("synthetic")
    if original["status"] not in (VIOLATION, "compilation failure"):
        raise Unsupported("requires a deterministic violation or compilation failure")
    base = Spec.model_validate(original["spec"])
    build = original.get("build", {})
    options = {k: build[k] for k in ("opt", "arch", "compiler") if k in build}
    if original["status"] == "compilation failure" and not any(
        log["exit"] for log in build.get("logs", [])
    ):
        raise Unsupported("cannot reduce unavailable tool or timeout")

    def matches(s):
        if mutation:
            return synthetic(s, mutation)
        return verify(s, **options)

    def preserves(r):
        if r["status"] != original["status"]:
            return False
        if r["status"] == VIOLATION:
            return bool(r["extra"]) and r["synthetic"] == mutation
        logs = r["build"]["logs"]
        return (
            len(logs) == len(build["logs"])
            and logs[-1]["stderr"] == build["logs"][-1]["stderr"]
        )

    history = []
    current = base
    result = matches(base)
    if not preserves(result):
        raise Unsupported("original failure did not reproduce")
    start = time.monotonic()
    while len(history) < budget:
        for change, candidate in reductions(current):
            if len(history) >= budget:
                break
            try:
                r = matches(candidate)
                ok = preserves(r)
                status = r["status"]
            except Unsupported as exc:
                ok = False
                status = str(exc)
            history.append(
                {
                    "change": change,
                    "candidate": candidate.model_dump(by_alias=True),
                    "status": status,
                    "accepted": ok,
                }
            )
            if ok:
                current = candidate
                result = r
                break
        else:
            break
    report = {
        "original": base.model_dump(by_alias=True),
        "final": current.model_dump(by_alias=True),
        "before": len(base.ops),
        "after": len(current.ops),
        "ratio_removed": 1 - len(current.ops) / len(base.ops),
        "seconds": time.monotonic() - start,
        "attempts": history,
        "budget": budget,
    }
    save(folder / "reduction.json", report)
    bundle(folder, result)
    return report


def padded():
    d = read("MP_ar").model_dump(by_alias=True)
    d["name"] = "MP_padded"
    d["memory"]["z"] = {"initial": 0}
    d["threads"].append(
        {
            "id": 2,
            "operations": [
                {"op": "store", "address": "z", "value": 1, "order": "relaxed"},
                {
                    "op": "load",
                    "address": "z",
                    "register": "unused",
                    "order": "relaxed",
                },
            ],
        }
    )
    d["outcome_of_interest"]["unused"] = 1
    return Spec.model_validate(d)


def optimize(name, folder: Path, iterations=0):
    """Preserve the MP stale payload exclusion on a single CTA."""
    if name != "MP_ar" or not 0 <= iterations <= 1000000:
        raise Unsupported("requires MP_ar, 0..1000000 instances")
    specs = []
    rows = []
    for variant in ("MP_ar", "MP_paired", "MP_mixed", "MP_relaxed", "MP_block"):
        s = read(variant)
        forbidden = key(target(s))
        states = solve(s, source(s), "cuda")["states"]
        row = {
            "name": variant,
            "property": "exclude " + forbidden,
            "source_safe": forbidden not in states,
            "ordered_ops": sum(o.order != "relaxed" for o in s.ops),
        }
        if row["source_safe"]:
            result = verify(s)
            row["status"] = result["status"]
            if result["status"] == PASS and forbidden not in result["target"]["states"]:
                specs.append(s)
        rows.append(row)
    if iterations and specs:
        from .runner import execute

        for _, d in execute(
            specs,
            "cuda",
            iterations=iterations,
            trials=3,
            output=folder / "raw",
            aggregation="verify",
        ):
            if d["alerts"] or d["invalid"] or d["counts"].get(d["target"]):
                raise RuntimeError("property or collection violation")
            row = next(r for r in rows if r["name"] == d["name"])
            row.update(
                throughput=d["throughput"],
                seconds=[t["seconds"] for t in d["trials"]],
                counts=d["counts"],
            )
        measured = [r for r in rows if "throughput" in r]
        for r in measured:
            r["pareto"] = not any(
                t["ordered_ops"] <= r["ordered_ops"]
                and t["throughput"] >= r["throughput"]
                and (
                    t["ordered_ops"] < r["ordered_ops"]
                    or t["throughput"] > r["throughput"]
                )
                for t in measured
            )
    save(folder / "optimization.json", rows)
    return rows
