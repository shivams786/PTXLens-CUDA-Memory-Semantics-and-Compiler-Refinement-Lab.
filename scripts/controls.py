from pathlib import Path

from gmml.runner import execute
from gmml.spec import read

for backend in ("cuda", "ptx"):
    file, d = next(
        execute(
            [read("experiments/control.yaml")],
            backend,
            iterations=100003,
            trials=2,
            batch=8192,
            output=Path("results/controls"),
        )
    )
    print(file, d["counts"])
    if d["counts"] != {d["target"]: 200006}:
        raise RuntimeError("control mismatch")
