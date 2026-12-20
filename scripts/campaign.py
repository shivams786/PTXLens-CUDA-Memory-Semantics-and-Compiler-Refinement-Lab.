from pathlib import Path

from gmml.runner import compatible, execute

for backend in ("cuda", "ptx"):
    specs = compatible(backend)
    for f, d in execute(
        specs,
        backend,
        iterations=100000,
        trials=2,
        delay=100,
        output=Path("results/suite"),
    ):
        print(f, d["valid"], d["alerts"], flush=True)
    for f, d in execute(
        [
            s
            for s in specs
            if s.name
            in ("SB_relaxed", "MP_ar", "SB_different_blocks", "MP_different_blocks")
        ],
        backend,
        iterations=1000000,
        trials=3,
        output=Path("results/large"),
    ):
        print(f, d["counts"], flush=True)
