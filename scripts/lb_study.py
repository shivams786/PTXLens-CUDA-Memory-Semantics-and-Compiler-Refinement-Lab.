"""Reproduce the load-buffering study or check its archived evidence."""

import argparse
import json
from pathlib import Path

from gmml.lb_study import models, run_gpu, summarize, validate_models


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("build/lb-study"))
    cli.add_argument("--gpu", action="store_true")
    cli.add_argument("--iterations", type=int, default=262144)
    cli.add_argument("--replay", type=Path)
    args = cli.parse_args()
    if args.replay:
        if args.gpu:
            cli.error("choose replay or measurement")
        reference = json.loads((args.replay / "models.json").read_text())
        data = json.loads((args.replay / "trials.json").read_text())
    else:
        reference = models(args.out)
        validate_models(reference)
        if not args.gpu:
            return
        data = run_gpu(args.out, args.iterations)
    print(json.dumps(summarize(data, reference), indent=2))


if __name__ == "__main__":
    main()
