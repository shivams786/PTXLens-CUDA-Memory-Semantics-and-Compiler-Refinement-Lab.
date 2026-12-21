"""Local research commands. No shell commands are read from evidence files."""

import json
import sys
from pathlib import Path

import typer

from .evaluation import DB, ROOT, evaluate, population, search
from .generation import check_transforms
from .investigate import minimize, mutation_suite, optimize, synthetic, triage
from .probes import save
from .refinement import PASS, VIOLATION, bundle, replay, verify
from .research_db import export, record
from .spec import Spec, read


def show(item):
    typer.echo(json.dumps(item, allow_nan=False))


def evidence(path):
    return json.loads((path / "bundle.json" if path.is_dir() else path).read_text())


def study_failed(r):
    compiled = r.get("compiler", {})
    return bool(
        r.get("mutations", {}).get("mismatches")
        or any(
            v["status"] not in (PASS, "unsupported source semantics")
            for v in compiled.get("rows", [])
        )
        or any(v["status"] != "pass" for v in compiled.get("metamorphic", []))
        or any(v["status"] == VIOLATION for v in compiled.get("matrix", []))
        or any(
            v["status"] != PASS or v.get("invalid") or v.get("unexpected")
            for v in r.get("generated", [])
        )
    )


def register(app):
    campaign = typer.Typer()
    research = typer.Typer()
    artifact = typer.Typer()
    app.add_typer(campaign, name="campaign")
    app.add_typer(research, name="research")
    app.add_typer(artifact, name="artifact")

    @app.command("generate-programs")
    def programs(count: int = 1000, seed: int = 42):
        show(population(count, seed))

    @app.command("fuzz")
    def fuzz(strategy: str = "semantic-coverage", budget: int = 50, seed: int = 42):
        show(search(strategy, budget, seed))

    @app.command("coverage")
    def coverage():
        show(
            {
                k: {
                    a: v
                    for a, v in d.items()
                    if a not in ("features", "corpus", "growth")
                }
                for k, d in export(DB, "coverage").items()
            }
        )

    @app.command("differential")
    def differential(name: str, arch: str = "86"):
        results = []
        for compiler, opt in (("nvcc", 0), ("nvcc", 2), ("nvcc", 3), ("clang++", 3)):
            r = verify(read(name), compiler=compiler, opt=opt, arch=arch)
            record(DB, "compiler", f"{name}/{compiler}/{opt}/{arch}", r)
            results.append(
                {
                    "compiler": compiler,
                    "opt": opt,
                    "status": r["status"],
                    "states": sorted(r.get("target", {}).get("states", {})),
                    "ptx": r.get("ptx_sha256"),
                }
            )
        show(results)
        if any(r["status"] == VIOLATION for r in results) or not any(
            r["status"] == PASS for r in results
        ):
            raise typer.Exit(2)

    @app.command("verify")
    @app.command("refine")
    @app.command("graph")
    def check(
        name: str,
        arch: str = "86",
        compiler: str = "nvcc",
        opt: int = 3,
        timeout: int = 5000,
        out: Path | None = None,
    ):
        s = read(name)
        r = verify(s, compiler=compiler, arch=arch, opt=opt, timeout=timeout)
        folder = out or ROOT / "checks" / s.name
        bundle(folder, r)
        record(DB, "verification", s.name, r)
        show(
            {
                "status": r["status"],
                "reason": r.get("reason"),
                "mapping": r["assumptions"][-1] if r["schema"] == 3 else "direct",
                "extra": r.get("extra"),
                "folder": str(folder),
            }
        )
        if r["status"] != PASS:
            raise typer.Exit(2)

    @app.command("mutate")
    def mutate(name: str, inject: str | None = None):
        s = read(name)
        if inject:
            r = synthetic(s, inject)
            folder = ROOT / "mutants" / (s.name + "-" + inject)
            bundle(folder, r)
            show({**triage(r), "folder": str(folder)})
        else:
            show(check_transforms(s))

    @app.command("mutation-test")
    def mutations(suite: str = "fundamental"):
        if suite != "fundamental":
            raise typer.BadParameter("available suite is fundamental")
        r = mutation_suite(ROOT / "mutants")
        show(r)
        if r["mismatches"]:
            raise typer.Exit(2)

    @app.command("minimize")
    def reduce_case(path: Path, budget: int = 20, out: Path = ROOT / "reduced"):
        result = minimize(evidence(path), out, budget)
        record(DB, "reduction", Spec.model_validate(result["original"]).digest, result)
        show({k: result[k] for k in ("before", "after", "seconds", "ratio_removed")})

    @app.command("minimize-hardware")
    def minimize_hardware(path: Path, out: Path = ROOT / "hardware-reduced"):
        from .investigate import reduce_hardware

        r = reduce_hardware(path, out)
        record(DB, "hardware-reduction", Spec.model_validate(r["spec"]).digest, r)
        show(r)

    @app.command("triage")
    def investigate(path: Path):
        r = triage(evidence(path))
        record(DB, "finding", r["cluster"], r)
        show(r)

    @app.command("reproduce")
    @artifact.command("validate")
    def validate(path: Path):
        show(replay(path))

    @app.command("optimize")
    def optimize_mp(name: str, iterations: int = 0):
        show(optimize(name, ROOT / "optimization", iterations))

    @campaign.command("run")
    @campaign.command("resume")
    def run_campaign(
        seed: int = 42,
        steps: int = 6,
        iterations: int = 100000,
        folder: Path | None = None,
    ):
        from .adaptive import run

        r = run(folder or ROOT / f"gpu-{seed}", seed, steps, iterations)
        record(DB, "campaign", str(seed), r)
        show(r["summary"])

    @campaign.command("compare")
    def compare(first: Path, second: Path):
        from .adaptive import compare as compare_runs

        show(compare_runs(first, second))

    @research.command("evaluate")
    def run_study(stage: str = "cpu"):
        print("Evaluating", stage, file=sys.stderr, flush=True)
        r = evaluate(stage)
        show({"completed": list(r), "report": str(ROOT / "evaluation.json")})
        if study_failed(r):
            raise typer.Exit(2)

    @research.command("export")
    def export_records(kind: str, out: Path):
        data = export(DB, kind, out)
        show({"rows": len(data), "path": str(out)})

    @research.command("report")
    def report(path: Path = ROOT / "evaluation.json", out: Path = ROOT / "figures"):
        from .research_figures import figures

        data = json.loads(path.read_text())
        figures(data, out)
        save(out / "summary.json", data)
        show({"figures": str(out), "sections": list(data)})
