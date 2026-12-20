"""Matched store-buffering replications including nonzero initial values."""

import subprocess
from pathlib import Path

from gmml.runner import execute
from gmml.spec import Spec, read


def cases():
    base = read("SB_different_blocks")
    cases = [base]
    for fenced in (False, True):
        s = read("SB_fences" if fenced else "SB_different_blocks")
        s.experiment.placement = "different_blocks"
        if not fenced:
            s.memory["x"].initial = 7
            s.memory["y"].initial = 9
            s.outcome_of_interest = {"r0": 9, "r1": 7}
            s.name = "SB_nonzero"
        else:
            s.name = "SB_fenced_blocks"
        cases.append(Spec.model_validate(s.model_dump(by_alias=True)))
    return cases


def main(layout="separated", backend=None):
    for b in [backend] if backend else ("ptx", "cuda"):
        for file, d in execute(
            cases(),
            b,
            iterations=1000000,
            trials=4,
            seed=901,
            batch=32768,
            block=128,
            layout=layout,
            uniform=True,
            output=Path(
                "results/replication" if layout == "separated" else "results/adjacent"
            ),
        ):
            print(file, d["counts"], flush=True)
            if d["index"] == 0:
                path = Path(d["build"])
                with (path / "replication.sass").open("w") as f:
                    subprocess.run(
                        ["cuobjdump", "--dump-sass", path / "lab"], stdout=f, check=True
                    )
            first, second = map(int, d["target"].split(","))
            possible = {f"{a},{c}" for a in (first, 1) for c in (second, 1)}
            if (
                d["alerts"]
                or d["invalid"]
                or d["incomplete"]
                or set(d["counts"]) - possible
                or (d["name"] == "SB_fenced_blocks" and d["counts"].get("0,0"))
            ):
                raise RuntimeError(file)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--layout", choices=["adjacent", "separated"], default="separated"
    )
    parser.add_argument("--backend", choices=["ptx", "cuda"])
    options = parser.parse_args()
    main(options.layout, options.backend)
