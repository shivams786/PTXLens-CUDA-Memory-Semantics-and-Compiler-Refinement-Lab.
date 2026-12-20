import csv
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from .analysis import analyze as stats
from .analysis import records
from .analysis import report as render
from .compiler import capture, compile_specs
from .compiler import generate as source
from .oracle import classify, target
from .oracle import formal as formal_status
from .research_cli import register
from .runner import compatible, execute
from .spec import ROOT, catalog, read

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
console = Console()
register(app)


@app.command()
def doctor():
    """Probe the toolchain and launch a one-thread atomic smoke test."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        solver = version("z3-solver")
    except PackageNotFoundError:
        solver = "unavailable, install the research extra"
    data = {
        "solver": solver,
        "os": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "python": sys.version,
        "formal": formal_status(),
        "catalog_model": {
            "installed": (ROOT / "ptx-pairs.cat").is_file(),
            "version": "3",
            "scope": "reviewed PTX inputs only",
        },
    }
    for tool in (
        "nvcc",
        "cmake",
        "ninja",
        "g++",
        "clang++",
        "nvidia-smi",
        "ncu",
        "nsys",
        "cuobjdump",
        "nvdisasm",
        "compute-sanitizer",
        "herd7",
    ):
        data[tool] = data["formal"]["tool"] if tool == "herd7" else shutil.which(tool)
        if data[tool] and tool in (
            "nvcc",
            "cmake",
            "ninja",
            "g++",
            "clang++",
            "nvidia-smi",
        ):
            try:
                data[tool] = capture(
                    tool,
                    *(
                        [
                            "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
                            "--format=csv",
                        ]
                        if tool == "nvidia-smi"
                        else ["--version"]
                    ),
                )
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
                data[tool] = str(e)
    try:
        path = compile_specs([read("CO_thread")], "cuda")
        data["runtime"] = capture(
            str(path / "lab"), "0", "1", "1", "32", "42", "0", "1"
        )
        if "H 1 1" not in data["runtime"]:
            raise ValueError("smoke outcome mismatch")
        data["features"] = (
            "int32 atomics, block/device/system scopes, shared/global and scoped PTX target SM70+"
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        data["error"] = str(e)
        console.print_json(data=data)
        raise typer.Exit(1)
    console.print_json(data=data)


@app.command()
def list_tests():
    for n in catalog():
        print(n)


@app.command()
def validate(path: Path):
    if not path.exists() and path.parts[:1] == ("litmus",):
        path = ROOT / path
    s = read(path)
    print(s.name, s.digest)


@app.command()
def describe(name: str):
    s = read(name)
    candidates = s.candidates()
    if candidates is None:
        from .pairs import CASES
        from .ptx_reference import enumerate_ptx

        if (
            s.name in CASES
            and json.loads((ROOT / "rules.json").read_text()).get(s.name) == s.digest
        ):
            candidates = list(enumerate_ptx(s))
    console.print_json(
        data={
            "spec": s.model_dump(by_alias=True),
            "sha256": s.digest,
            "candidates": candidates,
            "target": {b: classify(s, b, target(s)) for b in ("cuda", "ptx")},
            "reproduce": f"gmml run {name}",
        }
    )


@app.command()
def generate(
    name: str, backend: str | None = None, out: Path = Path("build/generated.cu")
):
    s = read(name)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(source([s], backend or s.experiment.backend))
    print(out)


@app.command()
def build(name: str, backend: str | None = None, arch: str | None = None, opt: int = 3):
    s = read(name)
    print(compile_specs([s], backend or s.experiment.backend, arch, opt))


@app.command()
def inspect(
    name: str,
    backend: str | None = None,
    format: str = "all",
    arch: str | None = None,
    opt: int = 3,
    matrix: bool = False,
):
    if format not in ("all", "ptx", "sass"):
        raise typer.BadParameter("ptx, sass, all")
    s = read(name)
    summaries = {}
    for b in ["cuda", "ptx"] if matrix else [backend or s.experiment.backend]:
        for level in [0, 3] if matrix else [opt]:
            p = compile_specs([s], b, arch, level, format)
            summaries[f"{b}-O{level}"] = dict(
                path=str(p), **json.loads((p / "summary.json").read_text())
            )
    console.print_json(data=summaries)


def show(it):
    bad = False
    for path, d in it:
        print(path, d["valid"], d["counts"], "alerts", d["alerts"], flush=True)
        bad |= bool(d["alerts"] or d["invalid"] or d["incomplete"])
    if bad:
        raise typer.Exit(2)


@app.command()
def run(
    name: str,
    backend: str | None = None,
    iterations: int | None = None,
    batch: int = 65536,
    block: int = 128,
    seed: int | None = None,
    delay: int = 0,
    trials: int = 1,
    warmup: int = 1,
    timeout: float = 60,
    memory: int = 64,
    output: Path = Path("results"),
    arch: str | None = None,
    opt: int = 3,
    layout: str = "compact",
    uniform: bool = False,
    aggregation: str = "host",
):
    s = read(name)
    show(
        execute(
            [s],
            backend or s.experiment.backend,
            iterations,
            batch,
            block,
            seed,
            delay,
            trials,
            warmup,
            timeout,
            memory,
            output,
            arch,
            opt,
            layout,
            uniform,
            aggregation,
        )
    )


@app.command()
def run_suite(
    category: str = "all",
    backend: str = "cuda",
    iterations: int = 100000,
    trials: int = 1,
    delay: int = 0,
    output: Path = Path("results"),
    aggregation: str = "host",
    batch: int = 65536,
    block: int = 128,
):
    specs = compatible(backend, category)
    print("Supported tests", len(specs), backend, category)
    show(
        execute(
            specs,
            backend,
            iterations,
            aggregation=aggregation,
            batch=batch,
            block=block,
            trials=trials,
            delay=delay,
            output=output,
        )
    )


@app.command()
def benchmark(iterations: int = 100000, trials: int = 3):
    show(
        execute(
            [read("SB_" + n) for n in ("relaxed", "ar", "seq_cst", "fences")],
            "cuda",
            iterations,
            trials=trials,
        )
    )


@app.command()
def analyze(path: Path):
    console.print_json(data=[stats(d) for d in records(path)])


@app.command()
def compare(first: Path, second: Path):
    if not first.is_file() or not second.is_file():
        raise typer.BadParameter("compare requires two individual JSON records")
    a, b = [stats(next(records(p))) for p in (first, second)]
    console.print_json(
        data={
            "first": a,
            "second": b,
            "rate_delta": b["rate"] - a["rate"]
            if a["target"] == b["target"]
            and a["name"].split("_")[0] == b["name"].split("_")[0]
            else None,
            "throughput_ratio": b["throughput"] / a["throughput"],
            "same_spec": a["sha256"] == b["sha256"],
        }
    )


@app.command()
def formal(
    name: str,
    manifest: Path | None = None,
    result: Path | None = None,
    pairs: Annotated[
        bool,
        typer.Option(
            "--catalog",
            "--pairs",
            help="Validate the reviewed PTX catalog model against the independent enumerator.",
        ),
    ] = False,
):
    from .herd import evaluate

    if result and not result.is_file():
        raise typer.BadParameter("formal requires one JSON result file")

    if pairs:
        from .pairs import check_pair

        if manifest:
            raise typer.BadParameter("choose either --pairs or --manifest")
        info = check_pair(read(name), next(records(result)) if result else None)
    else:
        info = evaluate(read(name), manifest, next(records(result)) if result else None)
    console.print_json(data=info)
    if info.get("alert") or (
        info["classification"] == "unsupported" and (result or pairs or manifest)
    ):
        raise typer.Exit(2)


@app.command()
def regression(
    path: Annotated[Path, typer.Argument()] = Path("results"), out: Path | None = None
):
    """Check every observed tuple and optionally compare stored and current rules."""
    from .spec import Spec

    if out and (out.suffix.lower() != ".csv" or out.with_suffix(".json").exists()):
        raise typer.BadParameter(
            "use a separate CSV path without an experiment JSON sidecar"
        )
    count = 0
    changes = 0
    failures = []
    rows = []
    for d in records(path, historical=True):
        s = Spec.model_validate(d["spec"])
        for k, previous in d["oracle"].items():
            current = classify(s, d["backend"], map(int, k.split(",")))
            label = current["classification"]
            n = d["counts"].get(k, 0)
            failed = n > 0 and label in ("forbidden", "outside model assumptions")
            changes += int(previous["classification"] != label)
            if failed:
                failures.append((s.name, k, current))
            if out:
                rows.append(
                    {
                        "name": s.name,
                        "sha256": s.digest,
                        "backend": d["backend"],
                        "build": d["build"],
                        "aggregation": d.get("aggregation", "host"),
                        "outcome": k,
                        "count": n,
                        "valid": d["valid"],
                        "target": k == d["target"],
                        "stored": previous["classification"],
                        "current": label,
                        "explanation": current["explanation"],
                        "failure": failed,
                    }
                )
        count += 1
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(
        count,
        "records checked",
        changes,
        "classification changes",
        len(failures),
        "alerts",
    )
    if failures:
        raise typer.BadParameter(str(failures[0]))


@app.command()
def report(path: Path, out: Path = Path("reports")):
    print(render(path, out))


@app.command()
def visualize(path: Path, out: Path = Path("reports")):
    render(path, out)
    print(out / "interactive.html")


@app.command()
def dashboard():
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard.py")],
        check=True,
    )


if __name__ == "__main__":
    app()
