"""Run unsuppressed Compute Sanitizer checks on one shared publication program."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from gmml.compiler import compile_specs
from gmml.runner import parse
from gmml.spec import Spec, read

CONTROL = "experiments/MP_shared_rmw.yaml"


def inspect_run(tool, spec, count, output, log, status):
    observed = parse(output, spec, count)
    allowed = {"0,0", "0,1", "1,1"}
    if spec.name == "MP_shared_rmw":
        allowed = {"0,0," + pair for pair in allowed}
    if observed["invalid"] or observed["counts"].keys() - allowed:
        raise ValueError("invalid or unexpected observation")
    pattern = (
        r"RACECHECK SUMMARY: (\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)"
        if tool == "racecheck"
        else r"ERROR SUMMARY: (\d+) errors?"
    )
    (summary,) = re.findall(pattern, log)
    if tool == "racecheck":
        hazards, errors, warnings = map(int, summary)
        if hazards != errors + warnings:
            raise ValueError("unexpected Racecheck severity")
    else:
        errors, warnings = int(summary), 0
    return {
        "counts": observed["counts"],
        "valid": observed["valid"],
        "exit": status,
        "errors": errors,
        "warnings": warnings,
        "clean": not (status or errors or warnings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", choices=["original", "rmw"])
    parser.add_argument("--out", type=Path, default=Path("build/shared-aligned"))
    args = parser.parse_args()
    name = args.program
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    source = read(CONTROL if name == "rmw" else "MP_shared")
    report = {
        "program": source.name,
        "sanitizer": subprocess.check_output(
            ["compute-sanitizer", "--version"], text=True
        ).strip(),
        "runs": {},
    }
    for backend in ("cuda", "ptx"):
        for placement in ("same_block", "different_warps"):
            data = source.model_dump(by_alias=True)
            data["experiment"]["placement"] = placement
            spec = Spec.model_validate(data)
            build = compile_specs([spec], backend, inspect="all")
            for tool in ("memcheck", "initcheck", "synccheck", "racecheck", "trace"):
                trace = tool == "trace"
                count = 1 if trace else 513
                mode = "racecheck" if trace else tool
                tag = f"{backend}-{placement}-{tool}"
                log = out / (tag + ".log")
                cmd = [
                    "compute-sanitizer",
                    "--tool",
                    mode,
                    "--error-exitcode",
                    "9",
                    "--log-file",
                    str(log),
                ]
                if trace:
                    cmd += [
                        "--racecheck-report",
                        "hazard",
                        "--racecheck-trace-sync",
                        "yes",
                    ]
                if mode == "initcheck":
                    cmd += ["--initcheck-address-space", "all"]
                cmd += [
                    str(build / "lab"),
                    "0",
                    str(count),
                    "128",
                    "128",
                    "42",
                    "0",
                    "32",
                ]
                run = subprocess.run(
                    cmd, check=False, text=True, capture_output=True, timeout=120
                )
                (out / (tag + ".txt")).write_text(run.stdout + "\n" + run.stderr)
                row = inspect_run(
                    mode, spec, count, run.stdout, log.read_text(), run.returncode
                )
                row.update(command=cmd, digest=spec.digest, build=str(build))
                report["runs"][tag] = row
                print(
                    tag,
                    row["exit"],
                    row["errors"],
                    row["warnings"],
                    row["counts"],
                    flush=True,
                )
                (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(r["clean"] for r in report["runs"].values()):
        raise SystemExit(9)


if __name__ == "__main__":
    main()
