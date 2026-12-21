"""Compare the five reviewed cases on the GPU with a fresh formal campaign."""

import argparse
import json
from pathlib import Path

from gmml.compiler import compile_specs
from gmml.pairs import validate_states
from gmml.probes import save
from gmml.runner import execute
from gmml.semantics import SPECIAL
from gmml.spec import Spec, read


def variant(name, backend, placement):
    d = read(name).model_dump(by_alias=True)
    d["experiment"].update(placement=placement, backend=backend)
    if backend == "cuda" and name in ("SB_membar", "RMW_red"):
        d["name"] += "_cuda"
        for t in d["threads"]:
            for o in t["operations"]:
                if o["op"] == "membar":
                    o["op"] = "fence"
                if o["op"] == "red":
                    # The harness records the extra return, then checks and projects it away.
                    o.update(op="fetch_add", register="old")
                    d["outcome_of_interest"]["old"] = 0
    return Spec.model_validate(d)


def project(counts, extra):
    if not extra:
        return counts
    if not all(k.startswith("0,") for k in counts):
        raise ValueError("unexpected old value")
    return {k[2:]: n for k, n in counts.items()}


def run(out):
    reference = json.loads((out / "summary.json").read_text())["cases"]
    for name in SPECIAL:
        s = read(name)
        case = reference[name]
        if (
            case["spec_sha256"] != s.digest
            or case["states"] != validate_states(s, case["raw"])[1]
        ):
            raise ValueError("stale formal evidence for " + name)
    rows = []
    for placement in ("same_block", "different_warps", "different_blocks"):
        names = [
            n
            for n in SPECIAL
            if not (
                n == "CO_thread"
                and placement != "same_block"
                or n == "MP_shared"
                and placement == "different_blocks"
            )
        ]
        for backend in ("ptx", "cuda"):
            specs = [variant(n, backend, placement) for n in names]
            if placement == "same_block":
                path = compile_specs(specs, backend, inspect="all")
                print(backend, path, flush=True)
                if backend == "ptx":
                    text = (path / "lab.ptx").read_text()
                    if (
                        "red.relaxed.gpu.global.add.u32" not in text
                        or "membar.gl;" not in text
                    ):
                        raise ValueError("missing inline PTX instructions")
            measurements = execute(
                specs,
                backend,
                iterations=100000,
                batch=32768,
                block=128,
                seed=42,
                delay=200,
                trials=2,
                warmup=1,
                aggregation="verify",
                output=out / "remaining-private",
            )
            for name, (_, d) in zip(names, measurements, strict=True):
                if (
                    d["valid"] != 200000
                    or d["alerts"]
                    or d["invalid"]
                    or d["incomplete"]
                ):
                    raise ValueError(name)
                counts = project(d["counts"], d["name"] == "RMW_red_cuda")
                if not set(counts) <= set(reference[name]["states"]):
                    raise ValueError((name, counts))
                row = {
                    k: d[k]
                    for k in (
                        "name",
                        "backend",
                        "sha256",
                        "binary_sha256",
                        "valid",
                        "seconds",
                    )
                }
                row.update(
                    case=name,
                    placement=placement,
                    counts=counts,
                    trials=[
                        {
                            k: t[k]
                            for k in ("counts", "reduced_batches", "fallback_batches")
                        }
                        for t in d["trials"]
                    ],
                )
                rows.append(row)
    if len(rows) != 24:
        raise ValueError("missing GPU runs")
    save(out / "remaining-gpu.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/versions"))
    run(parser.parse_args().out)
