import csv
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path

from .compiler import binary_hash, capture, compile_specs
from .oracle import classify, target
from .spec import catalog, read


def key(out):
    return ",".join(map(str, out))


def parse(stdout, s, n):
    hist = {}
    metadata = {}
    seen = set()
    for line in stdout.splitlines():
        tag, *v = line.split()
        if tag != "H" and tag in seen:
            raise ValueError("duplicate runtime metadata")
        seen.add(tag)
        if tag == "COLLECT":
            reduced, fallback, elapsed = v
            if (
                min(int(reduced), int(fallback)) < 0
                or not math.isfinite(float(elapsed))
                or float(elapsed) < 0
            ):
                raise ValueError("invalid collector metadata")
            metadata.update(
                reduced_batches=int(reduced),
                fallback_batches=int(fallback),
                collection_ms=float(elapsed),
            )
        elif tag == "SM":
            sm = list(map(int, v))
        elif tag == "META":
            same, invalid, seconds, ms, arch = v
        elif tag == "H":
            values = tuple(map(int, v[1:]))
            if any(not -(2**31) <= x < 2**31 for x in values):
                raise ValueError("invalid int32")
            k = key(values)
            if len(v) != 1 + len(s.regs) or k in hist or int(v[0]) < 1:
                raise ValueError("malformed histogram")
            hist[k] = int(v[0])
        else:
            raise ValueError("unexpected runtime output")
    if (
        not {"META", "SM"} <= seen
        or int(invalid) < 0
        or not math.isfinite(float(seconds))
        or float(seconds) <= 0
        or not math.isfinite(float(ms))
        or float(ms) < 0
    ):
        raise ValueError("invalid trial metadata")
    valid = sum(hist.values())
    if (
        valid + int(invalid) != n
        or not 0 <= int(same) <= valid
        or len(sm) != len(s.threads)
    ):
        raise ValueError("accounting mismatch")
    stride = {
        "same_block": 2,
        "same_warp": 1,
        "different_warps": 32,
        "different_blocks": 0,
    }[s.experiment.placement]
    sample = [
        {
            "role": i,
            "block": 0 if stride else i,
            "thread": i * stride,
            "warp": i * stride // 32,
            "lane": i * stride % 32,
            "sm": x,
        }
        for i, x in enumerate(sm)
    ]
    return {
        **metadata,
        "counts": hist,
        "valid": valid,
        "invalid": int(invalid),
        "same_sm": int(same),
        "different_sm": valid - int(same),
        "seconds": float(seconds),
        "launch_sync_ms": float(ms),
        "arch": arch,
        "first_instance": sample,
    }


def compatible(b, category="all"):
    specs = []
    for name in catalog():
        if category == "fundamental" and name.split("_")[0] not in (
            "SB",
            "LB",
            "MP",
            "IRIW",
            "WRC",
        ):
            continue
        if (
            category not in ("fundamental", "all")
            and name.split("_")[0] != category.upper()
        ):
            continue
        s = read(name)
        try:
            s.supports(b)
        except ValueError:
            continue
        specs.append(s)
    if not specs:
        raise ValueError("no compatible tests")
    return specs


def execute(
    specs,
    b,
    iterations=None,
    batch=65536,
    block=128,
    seed=None,
    delay=0,
    trials=1,
    warmup=1,
    timeout=60,
    memory=64,
    output=Path("results"),
    arch=None,
    opt=3,
    layout="compact",
    uniform=False,
    aggregation="host",
):
    integer_parameters = {
        "batch": batch,
        "block": block,
        "delay": delay,
        "memory": memory,
        "trials": trials,
        "warmup": warmup,
    }
    if any(type(value) is not int for value in integer_parameters.values()):
        raise TypeError(
            "batch, block, delay, memory, trials and warmup must be integers"
        )
    if seed is not None and type(seed) is not int:
        raise TypeError("seed must be an integer")
    if iterations is not None and type(iterations) is not int:
        raise TypeError("iterations must be an integer")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError("timeout must be a finite positive number")
    if not (
        aggregation in ("host", "gpu", "verify")
        and 1 <= batch <= 1000000
        and 1 <= block <= 1024
        and 0 <= delay <= 1000000
        and 1 <= memory <= 4096
        and trials >= 1
        and warmup >= 0
        and math.isfinite(timeout)
        and timeout > 0
        and (seed is None or 0 <= seed < 2**32)
        and (iterations is None or 1 <= iterations <= 10**12)
    ):
        raise ValueError("unsafe run parameters")
    path = compile_specs(specs, b, arch, opt, None, layout, uniform)
    executable = binary_hash(path)
    device = capture(
        "nvidia-smi",
        "--query-gpu=name,uuid,driver_version,compute_cap",
        "--format=csv,noheader",
    )
    output.mkdir(parents=True, exist_ok=True)
    for index, s in enumerate(specs):
        n = iterations or s.experiment.iterations
        base = s.experiment.seed if seed is None else seed
        file = output / f"{s.name}_{b}_{time.time_ns()}.json"
        d = {
            "name": s.name,
            "backend": b,
            "spec": s.model_dump(by_alias=True),
            "sha256": s.digest,
            "device_inventory": device,
            "build": str(path),
            "binary_sha256": executable,
            "index": index,
            "compiler": json.loads(
                (path / "commands.jsonl").read_text().splitlines()[0]
            ),
            "batch": batch,
            "block": block,
            "delay": delay,
            "seed": base,
            "warmup": warmup,
            "memory_mib": memory,
            "aggregation": aggregation,
            "layout": layout,
            "uniform": uniform,
            "requested": n * trials,
            "trials": [],
            "target": key(target(s)),
            "status": "running",
        }
        counts = Counter()
        try:
            for t in range(-warmup, trials):
                size = n if t >= 0 else min(batch, n)
                args = [
                    str(path / "lab"),
                    *map(
                        str,
                        [
                            index,
                            size,
                            min(batch, size),
                            block,
                            (base + t) % 2**32,
                            delay,
                            memory,
                        ],
                    ),
                ]
                if aggregation != "host":
                    args.append(aggregation)
                import sys

                print(
                    f"{s.name} {b} {t + 1}/{trials} ({size} instances)"
                    if t >= 0
                    else f"{s.name} warmup",
                    file=sys.stderr,
                    flush=True,
                )
                proc = subprocess.run(
                    args, check=False, capture_output=True, text=True, timeout=timeout
                )
                if proc.returncode:
                    raise RuntimeError(proc.stderr)
                row = parse(proc.stdout, s, size)
                if (
                    aggregation != "host"
                    and row.get("reduced_batches", 0) + row.get("fallback_batches", 0)
                    != (size + batch - 1) // batch
                ):
                    raise ValueError("collector batch mismatch")
                if t >= 0:
                    row["command"] = args
                    d["trials"].append(row)
                    counts.update(row["counts"])
            if binary_hash(path) != executable:
                raise ValueError("executable changed during measurement")
            d["status"] = "complete"
        except BaseException as exc:
            d.update(status="failed", error=repr(exc))
            raise
        finally:
            valid = sum(counts.values())
            invalid = sum(x["invalid"] for x in d["trials"])
            seconds = sum(x["seconds"] for x in d["trials"])
            judgments = {
                k: classify(s, b, tuple(map(int, k.split(","))))
                for k in sorted(set(counts) | {d["target"]})
            }
            alerts = [
                k
                for k in counts
                if judgments[k]["classification"]
                in ("forbidden", "outside model assumptions")
            ]
            d.update(
                counts=dict(counts),
                valid=valid,
                invalid=invalid,
                incomplete=n * trials - valid - invalid,
                seconds=seconds,
                throughput=valid / seconds if seconds else None,
                frequency={k: v / valid for k, v in counts.items()} if valid else {},
                oracle=judgments,
                alerts=alerts,
            )
            file.write_text(json.dumps(d, indent=2))
            with file.with_suffix(".csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["outcome", "count", "frequency", "classification"])
                for k, j in judgments.items():
                    w.writerow(
                        [k, counts[k], d["frequency"].get(k, 0), j["classification"]]
                    )
            if alerts or invalid or d["incomplete"]:
                file.with_suffix(".diagnostic.md").write_text(
                    f"# Review {file.name}\n\nAlerts {alerts}, invalid {invalid}, incomplete {d['incomplete']}. Recheck source, placement, disassembly and collection before drawing conclusions.\n"
                )
        yield file, d
