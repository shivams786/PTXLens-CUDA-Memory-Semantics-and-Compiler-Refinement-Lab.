"""Cross-check complete live Herd results, independent ISA choices and PTX data."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from pairs_gpu import separate_warps

from gmml.analysis import records
from gmml.oracle import classify, witnesses
from gmml.pairs import CASES, check_pair
from gmml.ptx_reference import ISA, shape
from gmml.runner import compatible, key
from gmml.spec import read


def verify_ptx(s, build):
    file = build / "lab.ptx"
    text = file.read_text()
    version = re.search(r"(?m)^\.version (\S+)", text).group(1)
    if version != "9.3":
        raise ValueError(f"review ISA version {version} before using this audit")
    entries = text.split(".visible .entry ")
    (body,) = [
        entry
        for entry in entries[1:]
        if f"kernel_{s.name}P3Row" in entry.splitlines()[0]
    ]
    tags = re.findall(
        r"(?m)^\s*((?:ld|st|atom|red)\.\w+\.(?:gpu|cta|sys)\.(?:global|shared)(?:\.\w+)+|fence\.\w+\.\w+|membar\.\w+)\s*[\s;]",
        body.replace(";", ";\n"),
    )
    expected = []
    pairs = []
    for op in s.ops:
        scope = {"thread": "cta", "block": "cta", "system": "sys", "device": "gpu"}[
            op.scope
        ]
        if op.op == "fence":
            expected.append(
                "fence." + ("sc" if op.order == "seq_cst" else "acq_rel") + "." + scope
            )
        elif op.op == "membar":
            expected.append("membar.gl")
        else:
            kind = {"load": "ld", "store": "st", "red": "red"}.get(op.op, "atom")
            suffix = {
                "fetch_add": "add.u32",
                "red": "add.u32",
                "exchange": "exch.b32",
                "cas": "cas.b32",
            }.get(op.op, "b32")
            semantics = op.order
            if semantics == "seq_cst":
                expected.append(f"fence.sc.{scope}")
                semantics = {"load": "acquire", "store": "relaxed"}[op.op]
                pairs.append(
                    (
                        expected[-1],
                        f"{kind}.{semantics}.{scope}.{s.memory[op.address].address_space}.{suffix}",
                    )
                )
            expected.append(
                f"{kind}.{semantics}.{scope}.{s.memory[op.address].address_space}.{suffix}"
            )
    for (fence, access), count in Counter(pairs).items():
        pattern = rf"(?m)^\s*{re.escape(fence)};\s*{re.escape(access)}\s"
        if len(re.findall(pattern, body)) != count:
            raise ValueError(f"{s.name} missing adjacent {fence} and {access}")
    if len(s.threads) == 1 and tags != expected:
        raise ValueError(f"{s.name} single-thread order mismatch")
    if Counter(tags) != Counter(expected):
        raise ValueError(f"{s.name} opcode mismatch {tags} vs {expected}")
    return {
        "file": str(file),
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "version": version,
        "instructions": tags,
    }


def sample_groups(history, fresh, warps):
    # Raw historical measurements are excluded from the published repository.
    groups = []
    if any(history.rglob("*.json")):
        groups.append(("historical", history))
    groups.append(("fresh", fresh))
    if warps.exists():
        groups.append(("warps", warps))
    return groups


def main():
    out = Path("reports/v3-validation")
    out.mkdir(exist_ok=True, parents=True)
    runs = {}
    if CASES != {s.name for s in compatible("ptx")}:
        raise ValueError("PTX catalog coverage changed")
    warps = Path("build/v3-warps")
    for name in sorted(CASES):
        s = read(name)
        result = check_pair(s, output=out)
        if result["classification"] == "unsupported":
            raise RuntimeError(result["reason"])
        known = 0
        for state in result["reference_choices"]:
            label = classify(s, "ptx", tuple(map(int, state.split(","))))[
                "classification"
            ]
            if label in ("allowed", "forbidden"):
                known += 1
                if (label == "allowed") != (state in result["states"]):
                    raise ValueError(f"oracle disagreement {name} {state} {label}")
        runs[name] = {
            "candidates": len(result["reference_choices"]),
            "oracle_known": known,
            "target_tuple": result["outcome"],
            "pattern": shape(s),
            "states": result["states"],
            "target": result["classification"],
            "digest": s.digest,
            "samples": {},
        }
        if len(s.threads) == 1 or all(o.order == "seq_cst" for o in s.ops):
            runs[name]["source_interleavings"] = sorted(
                key(v) for v in witnesses(s.model_dump_json(by_alias=True))
            )
        if (
            warps.exists()
            and s.experiment.placement == "same_block"
            and len(s.threads) > 1
        ):
            runs[name]["warps_digest"] = separate_warps(s).digest
    groups = sample_groups(Path("results"), Path("build/v3-gpu"), warps)
    for group, folder in groups:
        for d in records(folder):
            if d["backend"] != "ptx" or d["name"] not in runs:
                continue
            row = runs[d["name"]]
            if d["sha256"] != row["warps_digest" if group == "warps" else "digest"]:
                raise ValueError("unreviewed record digest")
            if group == "fresh":
                row["ptx"] = verify_ptx(read(d["name"]), Path(d["build"]))
            elif group == "warps":
                row["warps_ptx"] = verify_ptx(
                    separate_warps(read(d["name"])), Path(d["build"])
                )
            sample = row["samples"].setdefault(
                group, {"records": 0, "valid": 0, "counts": Counter()}
            )
            sample["records"] += 1
            sample["valid"] += d["valid"]
            sample["counts"].update(d["counts"])
    report = {
        "isa": ISA,
        "abi": "https://docs.nvidia.com/cuda/archive/13.3.0/ptx-writers-guide-to-interoperability/atomic-abi.html",
        "herd": result["tool_version"],
        "cat_sha256": result["model_sha256"],
        "model_version": result["version"],
        "decisions": sum(r["candidates"] for r in runs.values()),
        "permitted": sum(len(r["states"]) for r in runs.values()),
        "oracle_known": sum(r["oracle_known"] for r in runs.values()),
        "targets": Counter(r["target"] for r in runs.values()),
        "groups": {},
        "cases": runs,
    }
    alerts = []
    for name, row in runs.items():
        if "fresh" not in row["samples"]:
            raise ValueError(f"missing fresh run for {name}")
        if "warps_digest" in row and "warps" not in row["samples"]:
            raise ValueError(f"missing separate warp run for {name}")
        for group, sample in row["samples"].items():
            sample["hits"] = sample["counts"].get(key(row["target_tuple"]), 0)
            totals = report["groups"].setdefault(group, Counter())
            totals.update(
                cases=1,
                records=sample["records"],
                valid=sample["valid"],
                hits=sample["hits"],
                distinct_case_tuples=len(sample["counts"]),
                single_tuple_cases=int(len(sample["counts"]) == 1),
            )
            for state in sample["counts"].keys() - set(row["states"]):
                alerts.append([name, group, state, sample["counts"][state]])
    report["alerts"] = alerts
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for group, _ in groups:
        samples = [r["samples"][group] for r in runs.values() if group in r["samples"]]
        print(
            group, sum(v["records"] for v in samples), sum(v["valid"] for v in samples)
        )
    for name, row in runs.items():
        print(name, row["states"], row["target"])
    if alerts:
        raise ValueError(alerts)


if __name__ == "__main__":
    main()
