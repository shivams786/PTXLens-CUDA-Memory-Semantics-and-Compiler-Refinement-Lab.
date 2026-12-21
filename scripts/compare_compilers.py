"""O3 cold or cached comparisons with replay and live Herd state checks."""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gmml.evaluation import MATRIX_CASES, compare_targets
from gmml.pairs import check_pair
from gmml.probes import save
from gmml.refinement import PASS, bundle, replay, verify
from gmml.spec import catalog, read


def compare(out, name):
    s = read(name)
    results = {}
    row = {"input": s.digest}
    for compiler in ("nvcc", "clang++"):
        r = verify(s, compiler=compiler)
        folder = out / name / compiler
        bundle(folder, r)
        if r["status"] != PASS:
            raise ValueError(
                (
                    name,
                    compiler,
                    r["status"],
                    r.get("reason", r["build"].get("diagnostic")),
                )
            )
        replay(folder)
        results[compiler] = r
        build = r["build"]
        row[compiler] = {
            "hashes": build["hashes"],
            "version": next(
                (
                    line
                    for line in build["version"].splitlines()
                    if "Cuda compilation tools" in line
                ),
                build["version"].splitlines()[0],
            ),
            "ptx_isa": re.search(r"\.version\s+(\d+\.\d+)", r["ptx"])[1],
            "warnings": [
                log["stderr"].strip() for log in build["logs"] if log["stderr"].strip()
            ],
        }
    row["delta"] = compare_targets(*results.values())
    h = check_pair(s, output=out / "formal")
    row["herd"] = h["tool_version"]
    row["cat"] = h["model_sha256"]
    row["states"] = sorted(h["states"])
    for r in results.values():
        if any(
            sorted(r[side]["states"]) != row["states"] for side in ("source", "target")
        ):
            raise ValueError((name, "register set disagreement", row))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/comparison"))
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    cases = sorted(catalog()) if args.all else MATRIX_CASES
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {name: pool.submit(compare, args.out, name) for name in cases}
        summary = {}
        for name, job in jobs.items():
            row = summary[name] = job.result()
            print(name, len(row["states"]), row["delta"], flush=True)
    save(args.out / "comparison.json", summary)


if __name__ == "__main__":
    main()
