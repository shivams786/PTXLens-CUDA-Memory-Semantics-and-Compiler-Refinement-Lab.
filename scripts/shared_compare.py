"""Compare native CUDA and PTX publication runs against both formal state sets."""

from pathlib import Path

from pairs_gpu import separate_warps
from shared_audit import CONTROL

from gmml.pairs import check_pair
from gmml.runner import execute
from gmml.spec import read


def main():
    out = Path("build/shared-native")
    original = read("MP_shared")
    control = read(CONTROL)
    for source in (original, control):
        model = check_pair(source, output=Path("reports/shared-formal"))
        if model["classification"] != "forbidden":
            raise RuntimeError(model["reason"])
        allowed = set(model["states"])
        if source is original:
            reference = allowed
        elif allowed != {"0,0," + v for v in reference}:
            raise RuntimeError("control changes reader outcomes")
        for spec in (source, separate_warps(source)):
            for backend in ("cuda", "ptx"):
                file, record = next(
                    execute(
                        [spec],
                        backend,
                        iterations=100000,
                        trials=2,
                        batch=32768,
                        seed=3031,
                        output=out / spec.experiment.placement,
                    )
                )
                print(file, record["counts"], flush=True)
                if (
                    record["valid"] != 200000
                    or record["alerts"]
                    or record["invalid"]
                    or record["incomplete"]
                    or record["counts"].keys() - allowed
                ):
                    raise RuntimeError(file)


if __name__ == "__main__":
    main()
