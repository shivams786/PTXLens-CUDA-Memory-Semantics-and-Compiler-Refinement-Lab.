"""Isolate MP_shared warnings with an ordered control outside the measured suite."""

import subprocess
from pathlib import Path

from gmml.compiler import arch_default, generate
from gmml.spec import read


def main():
    out = Path("build/post-enable")
    out.mkdir(exist_ok=True, parents=True)
    spec = read("MP_shared")
    for backend in ("cuda", "ptx"):
        # Only lanes 0 and 2 survive the original role filter. Separate the
        # writer and reader with an explicit rendezvous for this control only.
        code = generate([spec], backend)
        assert "threadIdx.x!=role*2" in code and code.count("case 1:{") == 1
        code = code.replace("case 1:{", "}\n__syncwarp(0x5u);\nswitch(role){\ncase 1:{")
        exe = out / f"ordered-{backend}"
        src = exe.with_suffix(".cu")
        src.write_text(code)
        subprocess.run(
            [
                "nvcc",
                "-std=c++20",
                "-O3",
                "-lineinfo",
                f"-arch=sm_{arch_default()}",
                src,
                "-o",
                exe,
            ],
            check=True,
            timeout=300,
        )
        for tool in ("racecheck", "synccheck"):
            run = subprocess.run(
                [
                    "compute-sanitizer",
                    "--tool",
                    tool,
                    "--error-exitcode",
                    "9",
                    exe,
                    "0",
                    "513",
                    "128",
                    "128",
                    "42",
                    "0",
                    "32",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            log = out / f"{tool}-ordered-{backend}.log"
            log.write_text(run.stdout + run.stderr)
            print(
                log, run.returncode, run.stdout, run.stderr.splitlines()[-1], flush=True
            )
            run.check_returncode()
            if "H 513 1 1" not in run.stdout.splitlines():
                raise RuntimeError(f"Unexpected ordered outcome in {log}")


if __name__ == "__main__":
    main()
