"""Audit the LB disagreement with a cold NVCC build and reciprocal Herd controls."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from gmml.compiler import capture
from gmml.herd import observation
from gmml.lb_semantics import cuda_candidates, interleavings, ptx_candidates
from gmml.lb_study import TARGET, litmus, models, program, validate_models
from gmml.oracle import formal
from gmml.pairs import herd_states
from gmml.probes import digest, save
from gmml.refinement import PASS, bundle, replay, verify
from gmml.runner import key
from gmml.spec import ROOT, read

LOCAL = "ptx-pairs.cat"
RC = "rc11.cat"
CONTROLS = ("separated", "independent", "writer_first")


def derive():
    return {
        "cuda": list(cuda_candidates()),
        "ptx": list(ptx_candidates()),
        "sc": list(interleavings()),
    }


def strengthened():
    src = (ROOT / LOCAL).read_text()
    rule = "acyclic (data | rf) as NoThinAir"
    if src.count(rule) != 1:
        raise ValueError("unexpected local CAT")
    return src.replace(rule, "acyclic (po | rf) as NoThinAir")


def perturb(out):
    tool = formal()["tool"]
    rc = Path(capture(tool, "-libdir")) / RC
    if "acyclic (sb | rf) as no-thin-air" not in rc.read_text().splitlines():
        raise ValueError("review installed RC11 rule")
    changed = out / "diagnostic.cat"
    changed.write_text(strengthened())
    results = {}
    for kind in CONTROLS:
        case = out / f"{kind}.litmus"
        if case.read_text() != litmus(kind):
            raise ValueError("diagnostic input changed")
        results[kind] = {}
        for tag, args in (
            ("rc11_skip", ["-model", rc, "-skipcheck", "no-thin-air"]),
            ("local_strict", ["-model", changed]),
        ):
            p = subprocess.run(
                [tool, *args, case],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if p.stderr.strip():
                raise ValueError(p.stderr)
            results[kind][tag] = p.stdout
    return results


def validate(report, probe):
    ref = report["baseline"]
    validate_models(ref)
    if report["derivation"] != derive() or report["diagnostic_sha256"] != digest(
        strengthened().encode()
    ):
        raise ValueError("derivation or diagnostic drift")
    if (
        probe["spec"] != read(TARGET).model_dump(by_alias=True)
        or probe["status"] != PASS
        or probe["synthetic"] is not None
    ):
        raise ValueError("incorrect probe")
    if (
        digest(probe["source_code"].encode()) != report["cuda_sha256"]
        or digest(probe["ptx"].encode()) != report["ptx_sha256"]
        or probe["ptx_sha256"] != report["ptx_sha256"]
        or probe["build"]["hashes"]["roles.cu"] != report["cuda_sha256"]
    ):
        raise ValueError("changed compilation")
    if set(report["diagnostics"]) != set(CONTROLS):
        raise ValueError("incomplete diagnostic matrix")
    for kind in CONTROLS:
        base = ref["cases"][kind]["models"]
        relaxed = base[LOCAL]["states"]
        strict = base[RC]["states"]
        if (
            base["c11_orig.cat"]["states"] != relaxed
            or base["sc.cat"]["states"] != strict
        ):
            raise ValueError("baseline model drift")
        if kind == "separated":
            for side, language in (("source", "cuda"), ("target", "ptx")):
                states = sorted({r["tuple"] for r in report["derivation"][language]})
                if states != relaxed or sorted(probe[side]["states"]) != states:
                    raise ValueError("independent state disagreement")
                graph = probe[side]["states"]["1,1"]
                if (
                    sorted(graph["rf"]) != [[1, 2], [3, 0]]
                    or graph["dependencies"] != [[0, 1]]
                    or graph["sw"]
                    or graph["sc"]
                    or sorted(graph["po"]) != [[0, 1], [2, 3]]
                ):
                    raise ValueError("target graph mismatch")
            if sorted({r["tuple"] for r in interleavings()}) != strict:
                raise ValueError("interleaving disagreement")
        if set(relaxed) - set(strict) != (
            {"1,1"} if kind != "writer_first" else set()
        ) or not set(strict) <= set(relaxed):
            raise ValueError("unexpected baseline difference")
        for tag, expected in (("rc11_skip", relaxed), ("local_strict", strict)):
            raw = report["diagnostics"][kind][tag]
            allowed = observation(raw, "Study_" + kind) == "allowed"
            if (
                allowed != ("1,1" in expected)
                or "Condition exists (0:r0=1 /\\ 1:r1=1)" not in raw
                or sorted(map(key, herd_states(raw, program(kind)))) != expected
            ):
                raise ValueError("diagnostic disagreement")


def run(out):
    ref = models(out)
    with TemporaryDirectory() as cache:
        p = verify(read(TARGET), root=Path(cache))
    if p["status"] != PASS:
        raise ValueError(p["status"])
    bundle(out / "probe", p)
    replay(out / "probe")
    report = {
        "baseline": ref,
        "derivation": derive(),
        "diagnostics": perturb(out),
        "diagnostic_sha256": digest(strengthened().encode()),
        "ptx_sha256": p["ptx_sha256"],
        "cuda_sha256": p["build"]["hashes"]["roles.cu"],
    }
    validate(report, p)
    save(out / "disagreement.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("build/lb-disagreement"))
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    if args.replay:
        folder = Path("research")
        path = folder / "remaining" / (TARGET + ".json")
        replay(path)
        validate(
            json.loads((folder / "lb/disagreement.json").read_text()),
            json.loads(path.read_text()),
        )
    else:
        run(args.out)
    print("Independent LB checks and all six diagnostic comparisons matched.")
