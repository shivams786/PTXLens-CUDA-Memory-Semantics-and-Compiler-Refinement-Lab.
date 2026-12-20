"""Paired fixed and adaptive CUDA SB trials with portable, replayable checkpoints."""

import hashlib
import json
import math
import random
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from .compiler import binary_hash, capture, compile_specs
from .runner import execute
from .spec import read

ARMS = [
    {
        "name": "SB_same_warp",
        "layout": "compact",
        "uniform": False,
        "block": 64,
        "batch": 8192,
        "delay": 0,
    },
    {
        "name": "SB_different_warps",
        "layout": "compact",
        "uniform": False,
        "block": 128,
        "batch": 16384,
        "delay": 100,
    },
    {
        "name": "SB_different_blocks",
        "layout": "adjacent",
        "uniform": True,
        "block": 128,
        "batch": 32768,
        "delay": 0,
    },
    {
        "name": "SB_different_blocks",
        "layout": "separated",
        "uniform": True,
        "block": 128,
        "batch": 32768,
        "delay": 0,
    },
]
POLICIES = ("fixed", "adaptive")
TARGET = "0,0"


def _choose(seed, policy, history):
    order = list(range(len(ARMS)))
    random.Random(seed).shuffle(order)
    if policy == "fixed" or len(history) < len(order):
        return order[len(history) % len(order)]
    # Mean reward for varied outcomes and discoveries, plus UCB exploration.
    plays = Counter()
    rewards = Counter()
    seen = set()
    for row in history:
        arm = row["arm"]
        counts = row["counts"]
        plays[arm] += 1
        rewards[arm] += (
            len(counts) / 4 + len(counts.keys() - seen) + 2 * (TARGET in counts)
        )
        seen.update(counts)

    def score(i):
        return rewards[i] / plays[i] + math.sqrt(2 * math.log(len(history)) / plays[i])

    return max(order, key=score)


def _schedule(seed, rows):
    step = len(rows) // 2
    policy = POLICIES[(seed + step + len(rows) % 2) % 2]
    arm = _choose(seed, policy, [r for r in rows if r["policy"] == policy])
    return {
        "policy": policy,
        "arm": arm,
        "trial_seed": (step + seed) % 2**32,
        "config": ARMS[arm],
    }


def summarize(rows):
    result = {}
    for policy in POLICIES:
        counts = Counter()
        growth = []
        rates = []
        elapsed = 0
        first = None
        for r in rows:
            if r["policy"] != policy:
                continue
            counts.update(r["counts"])
            elapsed += r["seconds"]
            rates.append(r["counts"].get(TARGET, 0) / sum(r["counts"].values()))
            if first is None and counts[TARGET]:
                first = elapsed
            growth.append(len(counts))
        n = sum(counts.values())
        result[policy] = {
            "valid": n,
            "counts": dict(counts),
            "hits": counts[TARGET],
            "distinct": len(counts),
            "growth": growth,
            "seconds": elapsed,
            "throughput": n / elapsed if elapsed else None,
            "trial_sd": statistics.stdev(rates) if len(rates) > 1 else None,
            "first_hit_seconds": first,
            "trial_rates": rates,
        }
    return result


def _device():
    inventory = capture(
        "nvidia-smi",
        "--query-gpu=name,driver_version,compute_cap",
        "--format=csv,noheader",
    ).splitlines()
    if len(inventory) != 1:
        raise ValueError("requires a single inventoried GPU to bind results")
    model, driver, cap = map(str.strip, inventory[0].split(","))
    return {
        "model": model,
        "driver": driver,
        "capability": cap,
        "architecture": "sm_" + cap.replace(".", ""),
        "nvcc": capture("nvcc", "--version"),
    }


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _measure(folder, plan, n, device):
    args = plan["config"].copy()
    s = read(args.pop("name"))
    arch = device["architecture"][3:]
    build = compile_specs(
        [s], "cuda", arch, layout=args["layout"], uniform=args["uniform"]
    )
    if any(not (build / f"lab.{ext}").is_file() for ext in ("ptx", "sass")):
        compile_specs(
            [s],
            "cuda",
            arch,
            inspect="all",
            layout=args["layout"],
            uniform=args["uniform"],
        )
    hashes = {}
    for ext in ("ptx", "sass"):
        data = (build / ("lab." + ext)).read_text()
        if ext == "ptx":
            version = re.search(r"(?m)^\.version\s+([\d.]+)", data)[1]
            data = re.sub(r'(?m)^(\s*\.file\s+\d+\s+)"[^"]+"', r'\1"redacted"', data)
        digest = _hash(data.encode())
        hashes[ext] = digest
        _write(folder / f"{digest}.{ext}", data.encode())
    with tempfile.TemporaryDirectory() as tmp:
        _, d = next(
            execute(
                [s],
                "cuda",
                iterations=n,
                seed=plan["trial_seed"],
                arch=arch,
                output=Path(tmp),
                timeout=60,
                memory=64,
                warmup=0,
                aggregation="verify",
                **args,
            )
        )
    trial = d["trials"][0]
    if (
        d["invalid"]
        or d["alerts"]
        or d["incomplete"]
        or trial["arch"] != arch
        or d["binary_sha256"] != binary_hash(build)
    ):
        raise RuntimeError(f"failed measurement integrity for {plan}: {d['counts']}")
    return {
        "counts": d["counts"],
        "seconds": d["seconds"],
        "different_sm": trial["different_sm"],
        "compiler": d["compiler"],
        "binary": d["binary_sha256"],
        "ptx_version": version,
        "artifacts": hashes,
    }


def _parameters(seed, steps, iterations):
    if any(type(v) != int for v in (seed, steps, iterations)) or not (
        0 <= seed < 2**32 and 1 <= steps <= 1000 and 1 <= iterations <= 10**8
    ):
        raise ValueError("invalid campaign budget")
    return {
        "schema": 1,
        "seed": seed,
        "steps": steps,
        "iterations": iterations,
        "specs": {a["name"]: read(a["name"]).digest for a in ARMS},
        "assumptions": "Aligned device-scope relaxed int32 SB, paired collector verification, 64 MiB, single GPU",
    }


def load(path: Path):
    path = path / "campaign.json" if path.is_dir() else path
    d = json.loads(path.read_text())
    expected = _parameters(d["seed"], d["steps"], d["iterations"])
    if any(d[k] != v for k, v in expected.items()) or len(d["rows"]) > 2 * d["steps"]:
        raise ValueError("campaign metadata mismatch")
    checked = set()
    for i, r in enumerate(d["rows"]):
        plan = _schedule(d["seed"], d["rows"][:i])
        counts = r["counts"]
        if (
            any(r[k] != v for k, v in plan.items())
            or not counts.keys() <= {"0,0", "1,0", "0,1", "1,1"}
            or any(type(v) != int or v <= 0 for v in counts.values())
            or sum(counts.values()) != d["iterations"]
            or not (0 < r["seconds"] < math.inf)
            or not 0 <= r["different_sm"] <= d["iterations"]
        ):
            raise ValueError("inconsistent campaign trial")
        for ext in ("ptx", "sass"):
            h = r["artifacts"][ext]
            if not re.fullmatch("[0-9a-f]{64}", h):
                raise ValueError("bad artifact hash")
            f = path.parent / f"{h}.{ext}"
            if f not in checked and (f.is_symlink() or _hash(f.read_bytes()) != h):
                raise ValueError("campaign artifact mismatch")
            checked.add(f)
    if summarize(d["rows"]) != d["summary"]:
        raise ValueError("campaign summary mismatch")
    return d


def run(folder: Path, seed: int, steps: int, iterations: int):
    config = _parameters(seed, steps, iterations)
    config["device"] = _device()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "campaign.json"
    d = load(path) if path.exists() else {**config, "rows": []}
    if any(d[k] != v for k, v in config.items()):
        raise ValueError("resume requires identical configuration and environment")
    while len(d["rows"]) < 2 * steps:
        plan = _schedule(seed, d["rows"])
        row = {**plan, **_measure(folder, plan, iterations, d["device"])}
        d["rows"].append(row)
        d["summary"] = summarize(d["rows"])
        _write(path, json.dumps(d, indent=2, allow_nan=False).encode())
    return load(path)


def compare(first: Path, second: Path):
    a, b = load(first), load(second)
    if any(a[k] != b[k] for k in ("seed", "steps", "iterations", "specs")) or any(
        len(d["rows"]) != 2 * d["steps"] for d in (a, b)
    ):
        raise ValueError("comparison requires matched complete budgets")
    return {
        "devices": [a["device"], b["device"]],
        "summaries": [a["summary"], b["summary"]],
        "matched_launch_pairs": sum(
            x["config"] == y["config"] for x, y in zip(a["rows"], b["rows"])
        ),
        "interpretation": "Descriptive comparison only. Adaptive trajectories, driver and compiler can differ.",
    }
