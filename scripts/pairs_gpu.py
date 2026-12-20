"""Compile the reviewed inline PTX cases and collect separate validation records."""

import argparse
from pathlib import Path

from gmml.compiler import compile_specs
from gmml.runner import compatible, execute
from gmml.spec import Spec


def separate_warps(spec):
    if spec.experiment.placement != "same_block":
        raise ValueError(spec.name)
    data = spec.model_dump(by_alias=True)
    data["experiment"]["placement"] = "different_warps"
    return Spec.model_validate(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warps", action="store_true")
    warps = parser.parse_args().warps
    specs = compatible("ptx")
    if warps:
        specs = [
            separate_warps(s)
            for s in specs
            if s.experiment.placement == "same_block" and len(s.threads) > 1
        ]
    build = compile_specs(specs, "ptx", inspect="ptx")
    print(build, flush=True)
    for f, d in execute(
        specs,
        "ptx",
        iterations=100000,
        trials=2,
        batch=32768,
        seed=3031,
        output=Path("build/v3-warps" if warps else "build/v3-gpu"),
    ):
        print(f, d["counts"], flush=True)
        if d["alerts"] or d["invalid"] or d["incomplete"]:
            raise RuntimeError(f)
