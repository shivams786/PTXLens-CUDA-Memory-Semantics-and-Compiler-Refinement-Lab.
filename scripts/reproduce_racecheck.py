"""Differential diagnosis of shared-memory Racecheck reports on SM 8.6."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/minrace"
BASE = ROOT / "experiments/racecheck_min.cu"


def sources():
    original = BASE.read_text()
    yield "cuda", original
    start = original.index("    cuda::atomic_ref")
    end = original.index("\n}", start)
    for name, store, load in (
        ("ptx", "release.cta", "acquire.cta"),
        ("relaxed", "relaxed.cta", "relaxed.cta"),
        ("weak", "weak", "weak"),
        ("ordered", "weak", "weak"),
    ):
        body = f"""    unsigned addr = __cvta_generic_to_shared(&word);
    if (threadIdx.x == 0)
        asm volatile("st.{store}.shared.b32 [%0], %1;" :: "r"(addr), "r"(1) : "memory");
"""
        if name == "ordered":
            body += "    __syncthreads();\n"
        body += f"""    if (threadIdx.x == reader) {{
        int seen;
        asm volatile("ld.{load}.shared.b32 %0, [%1];" : "=r"(seen) : "r"(addr) : "memory");
        *result = seen;
    }}"""
        yield name, original[:start] + body + original[end:]


def encoding(sass):
    # Hash both 64-bit halves of every sm_86 instruction, including scheduling
    # bits. Exclude fatbinary metadata, debug paths and host code.
    if len(re.findall(r"Function\s*:", sass)) != 1 or "probe" not in sass:
        raise ValueError("expected one probe kernel")
    words = re.findall(r"/\* 0x([0-9a-fA-F]{16}) \*/", sass)
    pcs = re.findall(r"/\*[0-9a-fA-F]{4,}\*/", sass)
    if not pcs or len(words) != 2 * len(pcs):
        raise ValueError("incomplete instruction dump")
    return hashlib.sha256(bytes.fromhex("".join(words))).hexdigest()


def diagnose(log, status, output, reader):
    m = re.fullmatch(rf"reader={reader} value=([01])\s*", output)
    if not m:
        raise ValueError("missing or invalid device result")
    (summary,) = re.findall(
        r"RACECHECK SUMMARY: (\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)",
        log,
    )
    hazards, errors, warnings = map(int, summary)
    if hazards != errors + warnings or status != (9 if hazards else 0):
        raise ValueError("inconsistent Racecheck exit or summary")
    offsets = re.findall(
        r"Potential (?:RAW|WAR) hazard detected at __shared__ (0x[0-9a-fA-F]+)", log
    )
    if hazards and (
        sorted(int(x, 16) for x in offsets) != [0, 1, 2, 3]
        or log.count(f"Read Thread ({reader},0,0)") != 4
        or log.count("Write Thread (0,0,0)") != 4
    ):
        raise ValueError("unexpected hazard location or participant")
    return {"value": int(m[1]), "exit": status, "errors": errors, "warnings": warnings}


def command(*args):
    return subprocess.check_output(args, text=True, timeout=180)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "tool": command("compute-sanitizer", "--version").strip(),
        "compiler": command("nvcc", "--version").strip(),
        "gpu": command(
            "nvidia-smi",
            "--query-gpu=name,driver_version,compute_cap",
            "--format=csv,noheader",
        ).strip(),
        "cases": {},
    }
    for name, src in sources():
        path = OUT / name
        path.mkdir(exist_ok=True)
        cu = path / "probe.cu"
        cu.write_text(src)
        exe = path / "probe"
        args = ["nvcc", "-std=c++20", "-arch=sm_86", "-O3", "-lineinfo", cu]
        command(*args, "-o", exe)
        command(*args, "-ptx", "-o", path / "probe.ptx")
        sass = command("cuobjdump", "--dump-sass", exe)
        (path / "probe.sass").write_text(sass)
        row = {"kernel_sha256": encoding(sass), "runs": {}}
        report["cases"][name] = row
        for reader in (2, 32):
            log = path / f"race-{reader}.log"
            run = subprocess.run(
                [
                    "compute-sanitizer",
                    "--tool",
                    "racecheck",
                    "--racecheck-report",
                    "hazard",
                    "--error-exitcode",
                    "9",
                    "--log-file",
                    log,
                    exe,
                    str(reader),
                ],
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
            (path / f"output-{reader}.txt").write_text(run.stdout + run.stderr)
            result = diagnose(log.read_text(), run.returncode, run.stdout, reader)
            row["runs"][reader] = result
            print(name, reader, result, flush=True)
    cases = report["cases"]
    report["relaxed_weak_identical"] = (
        cases["relaxed"]["kernel_sha256"] == cases["weak"]["kernel_sha256"]
    )
    print(
        "Identical relaxed/weak kernel instructions", report["relaxed_weak_identical"]
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(r["exit"] or r["value"] != 1 for r in cases["ordered"]["runs"].values()):
        raise RuntimeError("ordered negative control failed")
    if any(not r["exit"] for r in cases["weak"]["runs"].values()):
        raise RuntimeError("positive control did not reproduce")
    # Preserve failing status for the supposedly race-free kernels.
    if any(
        r["exit"] for k in ("cuda", "ptx", "relaxed") for r in cases[k]["runs"].values()
    ):
        raise SystemExit(9)


if __name__ == "__main__":
    main()
