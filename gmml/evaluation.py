"""Deterministic study protocols. Only completed units enter the ledger."""

import json
import statistics
import time
from collections import Counter
from pathlib import Path

from .generation import canonical, generate, transformations
from .investigate import minimize, mutation_suite, optimize, padded, synthetic
from .oracle import target
from .probes import save
from .refinement import PASS, bundle, replay, verify
from .research_db import database, put, record
from .runner import key
from .semantics import solve, source
from .spec import catalog, read

ROOT = Path("build/research")
DB = ROOT / "lab.sqlite"


def population(count, seed, dbpath=DB):
    start = time.monotonic()
    levels = Counter()
    with database(dbpath) as db, db:
        for s in generate(count, seed):
            put(db, "program", canonical(s), s.model_dump(by_alias=True))
            levels[len(s.ops)] += 1
    seconds = time.monotonic() - start
    return {
        "validated": sum(levels.values()),
        "seed": seed,
        "seconds": seconds,
        "per_second": count / seconds,
        "levels": dict(levels),
    }


def search(strategy, budget, seed, dbpath=DB, deduplicate=True):
    from .generation import fuzz

    start = time.monotonic()
    report = fuzz(strategy, budget, seed, deduplicate=deduplicate)
    report["seconds"] = time.monotonic() - start
    record(dbpath, "coverage", f"{strategy}/{budget}/{seed}/{deduplicate}", report)
    return {k: v for k, v in report.items() if k not in ("features", "corpus")}


def benchmark_solver():
    rows = []
    for name in ("CO_rr", "MP_ar", "SB_fences", "WRC_ar", "IRIW_seq_cst"):
        s = read(name)
        trials = [solve(s, source(s), "cuda") for _ in range(3)]
        times = [t["seconds"] for t in trials]
        rows.append(
            {
                "name": name,
                "events": len(s.ops),
                "states": len(trials[0]["states"]),
                "seconds": times,
                "median": statistics.median(times),
            }
        )
    return rows


def metamorphic(s, base):
    rows = []
    for name, other, relation, projection in transformations(s):
        r = verify(other)
        row = {
            "name": name,
            "relationship": relation,
            "projection": projection,
            "program": s.name,
            "status": r["status"],
        }
        if r["status"] == base["status"] == PASS:
            for side in ("source", "target"):
                before = set(base[side]["states"])
                after = {
                    ",".join(k.split(",")[i] for i in projection)
                    for k in r[side]["states"]
                }
                if relation == "equivalent":
                    ok = after == before
                elif relation == "subset":
                    ok = after <= before
                else:
                    ok = key(target(s)) not in before and key(target(s)) not in after
                row[side] = ok
            row["status"] = "pass" if row["source"] and row["target"] else "candidate"
        rows.append(row)
    return rows


def compiler_study(root=ROOT):
    rows = []
    transformed = []
    for name in catalog():
        s = read(name)
        result = verify(s)
        bundle(root / "catalog" / name, result)
        record(root / "lab.sqlite", "verification", name, result)
        row = {"name": name, "status": result["status"], "reason": result.get("reason")}
        if result["status"] == PASS:
            replay(root / "catalog" / name)
            row.update(
                source=len(result["source"]["states"]),
                target=len(result["target"]["states"]),
                seconds=result["target"]["seconds"],
            )
            from .ptx_reference import enumerate_ptx, permitted

            reference = {key(x) for x in permitted(enumerate_ptx(s))}
            if reference != set(result["target"]["states"]):
                raise ValueError(f"reference disagreement for {name}")
            if name in ("MP_ar", "SB_fences", "WRC_ar"):
                transformed.extend(metamorphic(s, result))
        rows.append(row)
    matrix = []
    for name in ("SB_relaxed", "MP_ar", "IRIW_seq_cst"):
        for compiler, opt in (("nvcc", 0), ("nvcc", 2), ("nvcc", 3), ("clang++", 3)):
            result = verify(read(name), compiler=compiler, opt=opt)
            record(root / "lab.sqlite", "compiler", f"{name}/{compiler}/{opt}", result)
            matrix.append(
                {
                    "name": name,
                    "compiler": compiler,
                    "opt": opt,
                    "status": result["status"],
                    "ptx": result.get("ptx_sha256"),
                }
            )
    return {
        "rows": rows,
        "counts": dict(Counter(r["status"] for r in rows)),
        "metamorphic": transformed,
        "matrix": matrix,
    }


def evaluate(stage, root=ROOT):
    root.mkdir(exist_ok=True, parents=True)
    path = root / "evaluation.json"
    study = json.loads(path.read_text()) if path.exists() else {}
    if stage not in ("cpu", "compiler", "gpu", "full"):
        raise ValueError("choose cpu, compiler, gpu or full")
    if stage in ("cpu", "full"):
        cohort = population(10000, 42, root / "lab.sqlite")
        strategies = [
            search(method, 50, seed, root / "lab.sqlite")
            for seed in (42, 43, 44)
            for method in ("fixed", "random", "grammar", "semantic-coverage")
        ]
        study["cpu"] = {
            "generation": cohort,
            "comparisons": strategies,
            "solver": benchmark_solver(),
            "no_dedup": [
                search("semantic-coverage", 50, seed, root / "lab.sqlite", False)
                for seed in (42, 43, 44)
            ],
        }
        save(path, study)
    if stage in ("compiler", "full"):
        study["compiler"] = compiler_study(root)
        save(path, study)
        study["mutations"] = mutation_suite(root / "mutants")
        for row in study["mutations"]["rows"]:
            record(
                root / "lab.sqlite",
                "mutation",
                row["name"] + "/" + row["mutation"],
                row,
            )
        original = synthetic(padded(), "lose-release")
        bundle(root / "padded", original)
        study["reduction"] = minimize(original, root / "reduced")
        record(root / "lab.sqlite", "reduction", "padded", study["reduction"])
        save(path, study)
    if stage in ("gpu", "full"):
        from .adaptive import run

        study["gpu"] = []
        for seed in (42, 43, 44):
            campaign = run(root / f"gpu-{seed}", seed, 6, 100000)
            record(root / "lab.sqlite", "campaign", str(seed), campaign)
            study["gpu"].append({"seed": seed, "summary": campaign["summary"]})
            save(path, study)
        from .generated_study import study as generated_study

        study["generated"] = generated_study(root / "generated")
        for row in study["generated"]:
            record(root / "lab.sqlite", "generated", row["name"], row)
        study["optimization"] = optimize("MP_ar", root / "optimization", 100000)
        save(path, study)
    return study
