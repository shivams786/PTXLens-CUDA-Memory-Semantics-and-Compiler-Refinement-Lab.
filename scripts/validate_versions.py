"""Live NVCC, symbolic, independent reference, Herd7 and optional GPU comparison."""

import argparse
import subprocess
from pathlib import Path

from gmml.pairs import check_pair, herd_states, translate
from gmml.probes import save
from gmml.refinement import PASS, VIOLATION, bundle, mutate_ptx, replay, verify
from gmml.runner import execute, key
from gmml.semantics import SPECIAL
from gmml.spec import ROOT, Spec, catalog, read

NEW = (
    "CO_ww",
    "CO_rw",
    "RMW_add",
    "RMW_compare",
    "RMW_exchange",
    "RMW_release_sequence",
)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def compare(out):
    rows = {}
    for name in (*SPECIAL, *NEW, *sorted(set(catalog()) - set(NEW) - set(SPECIAL))):
        s = read(name)
        r = verify(s)
        print(
            name,
            SPECIAL.get(name, "direct"),
            r["status"],
            r.get("reason", ""),
            flush=True,
        )
        require(r["status"] == PASS, name)
        folder = out / name
        bundle(folder, r)
        replay(folder)
        h = check_pair(s, output=out / "formal")
        require(h.get("states"), "Herd7 required")
        expected = sorted(h["states"])
        require(
            expected == sorted(r["source"]["states"]) == sorted(r["target"]["states"]),
            (name, expected, list(r["source"]["states"]), list(r["target"]["states"])),
        )
        rows[name] = {k: h[k] for k in ("spec_sha256", "litmus_sha256", "raw")}
        rows[name].update(
            states=expected, ptx_sha256=r["ptx_sha256"], schema=r["schema"]
        )
        if name == "RMW_release_sequence":
            neg = verify(
                s, mutate_ptx(r["ptx"], "lose-release"), synthetic="lose-release"
            )
            require(neg["status"] == VIOLATION, neg["status"])
            bundle(out / "negative", neg)
            replay(out / "negative")
            path = out / "weakened.litmus"
            path.write_text(
                translate(s).replace("memory_order_release", "memory_order_relaxed")
            )
            p = subprocess.run(
                [h["tool"], "-model", ROOT / "ptx-pairs.cat", path],
                timeout=60,
                check=True,
                text=True,
                capture_output=True,
            )
            (out / "negative.herd").write_text(p.stdout)
            require(
                not p.stderr.strip()
                and sorted(map(key, herd_states(p.stdout, s)))
                == sorted(neg["target"]["states"]),
                p.stdout,
            )
            rows[name]["weakened_extra"] = neg["extra"]
            rows[name]["weakened_raw"] = p.stdout
    return {
        "cases": rows,
        "herd": h["tool_version"],
        "cat": h["model_sha256"],
        "solver": r["source"]["solver"],
    }


def hardware(out, cases):
    runs = []
    for placement in ("same_block", "different_warps", "different_blocks"):
        specs = []
        for name in NEW:
            d = read(name).model_dump(by_alias=True)
            d["experiment"]["placement"] = placement
            specs.append(Spec.model_validate(d))
        for backend in ("cuda", "ptx"):
            for _, row in execute(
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
                output=out / "private",
            ):
                require(
                    row["valid"] == 200000
                    and not (row["alerts"] or row["invalid"] or row["incomplete"]),
                    row["name"],
                )
                require(
                    set(row["counts"]) <= set(cases[row["name"]]["states"]),
                    row["counts"],
                )
                record = {
                    k: row[k]
                    for k in (
                        "name",
                        "backend",
                        "sha256",
                        "binary_sha256",
                        "counts",
                        "seconds",
                        "valid",
                        "target",
                    )
                }
                record.update(
                    placement=placement,
                    trials=[
                        {
                            k: t[k]
                            for k in ("counts", "reduced_batches", "fallback_batches")
                        }
                        for t in row["trials"]
                    ],
                )
                runs.append(record)
    require(len(runs) == 36, "missing run")
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/versions"))
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    data = compare(args.out)
    save(args.out / "summary.json", data)
    if args.gpu:
        data["gpu"] = hardware(args.out, data["cases"])
        save(args.out / "summary.json", data)


if __name__ == "__main__":
    main()
