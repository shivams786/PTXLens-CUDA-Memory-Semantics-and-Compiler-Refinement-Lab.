"""Paired SB experiment. Keep each run in a separate directory."""

import subprocess
from pathlib import Path

from gmml.runner import execute
from gmml.spec import read


def main():
    output = Path("results/probe")
    if output.exists() and list(output.glob("*.json")):
        raise FileExistsError("Archive the previous probe first")
    specs = [
        read("SB_" + name)
        for name in ("same_warp", "different_warps", "different_blocks", "fences")
    ]
    for backend in ("ptx", "cuda"):
        for uniform in (True, False):
            for layout in ("separated", "adjacent"):
                for file, d in execute(
                    specs,
                    backend,
                    iterations=250000,
                    trials=2,
                    delay=0,
                    batch=32768,
                    layout=layout,
                    uniform=uniform,
                    output=output,
                ):
                    print(
                        backend,
                        layout,
                        uniform,
                        d["name"],
                        d["counts"],
                        d["alerts"],
                        flush=True,
                    )
                    if d["index"] == 0:
                        build = Path(d["build"])
                        with (build / "probe.sass").open("w") as f:
                            subprocess.run(
                                ["cuobjdump", "--dump-sass", build / "lab"],
                                stdout=f,
                                check=True,
                            )
                    if d["alerts"] or d["invalid"] or d["incomplete"]:
                        raise RuntimeError(file)


if __name__ == "__main__":
    main()
