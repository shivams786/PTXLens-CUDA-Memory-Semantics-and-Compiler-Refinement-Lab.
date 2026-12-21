"""Observation-level bounded translation checks and data-only replay."""

import json
import re
from pathlib import Path

from .probes import MappingError, compile_probe, digest, parse_ptx, render, save
from .semantics import Unsupported, dot, solve, source, special
from .spec import Spec
from .versions import VERSION, needs_versions, replay_versions

PASS = "refinement established within the supported bounded model"
VIOLATION = "candidate refinement violation"


def verify(s: Spec, ptx=None, *, timeout=5000, synthetic=None, **config):
    result = {
        "schema": 1,
        "spec": s.model_dump(by_alias=True),
        "projection": s.regs,
        "synthetic": synthetic,
        "assumptions": [
            "independent composable roles",
            "one 32-bit writer per global location",
            "disjoint aligned words",
            "one device and inclusive scopes",
            "no external writers",
            "straight-line execution",
        ],
        "replay": "gmml reproduce <bundle.json>",
    }
    stage = "unsupported source semantics"
    try:
        original = source(s)
        if needs_versions(s):
            result["assumptions"][1] = (
                "per-location serialized int32 modifications and indivisible RMWs"
            )
            result["schema"] = 2
        if note := special(s):
            result["schema"] = 3
            result["assumptions"].append(note)
            if s.shared:
                result["assumptions"][1] = "one 32-bit writer per shared location"
        result["source_code"] = render(s)
        if ptx is None:
            build = compile_probe(s, **config)
            ptx = build.pop("ptx", "")
            result["build"] = build
            if build["status"] != "compiled":
                return {**result, "status": "compilation failure"}
        result.update(ptx=ptx, ptx_sha256=digest(ptx.encode()))
        stage = "unsupported target semantics"
        target = parse_ptx(s, ptx)
        stage = "model applicability failure"
        a = result["source"] = solve(s, original, "cuda", timeout)
        b = result["target"] = solve(s, target, "ptx", timeout)
        extra = sorted(set(b["states"]) - set(a["states"]))
        result.update(status=VIOLATION if extra else PASS, extra=extra)
        if extra:
            result["witness"] = b["states"][extra[0]]
            result["exclusion"] = exclusion(s, a, extra[0], timeout)
    except MappingError as exc:
        result.update(status="incomplete operation mapping", reason=str(exc))
    except TimeoutError as exc:
        result.update(status="solver timeout", reason=str(exc))
    except (Unsupported, ValueError) as exc:
        result.update(status=stage, reason=str(exc))
    return result


def observation_constraint(s, side, i, value):
    import z3 as z

    if side["version"] == VERSION:
        return z.BitVec(f"value_{i}", 32) == value
    return z.Bool(f"written_{i}") == (
        value != s.memory[side["events"][i]["address"]].initial
    )


def exclusion(s, a, outcome, timeout):
    import z3 as z

    solver = z.Solver()
    solver.set(timeout=timeout)
    solver.from_string(a["smt2"])
    for name, value in zip(s.regs, map(int, outcome.split(",")), strict=True):
        i = next(i for i, e in enumerate(a["events"]) if e["register"] == name)
        solver.assert_and_track(
            observation_constraint(s, a, i, value),
            f"obs_{i}",
        )
    if solver.check() != z.unsat:
        raise TimeoutError("source exclusion not established")
    return {"result": "unsat", "core": [str(x) for x in solver.unsat_core()]}


def bundle(folder: Path, result):
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "bundle.json", result)
    if "ptx" in result:
        (folder / "roles.ptx").write_text(result["ptx"])
        (folder / "roles.cu").write_text(result["source_code"])
    for side in ("source", "target"):
        if side in result:
            (folder / (side + ".smt2")).write_text(result[side]["smt2"])
    if "target" in result:
        graph = result.get("witness", next(iter(result["target"]["states"].values())))
        (folder / "execution.dot").write_text(dot(graph))


def replay(path: Path):
    """Rebuild semantics, recheck every enumerated state against stored SMT, never run a supplied command."""
    import z3 as z

    data = json.loads((path / "bundle.json" if path.is_dir() else path).read_text())
    for file, expected in (
        ("roles.cu", data.get("source_code")),
        ("roles.ptx", data.get("ptx")),
        ("source.smt2", data.get("source", {}).get("smt2")),
        ("target.smt2", data.get("target", {}).get("smt2")),
    ):
        sidecar = (path if path.is_dir() else path.parent) / file
        if (path.is_dir() or sidecar.exists()) and (
            not sidecar.is_file() or sidecar.read_text() != expected
        ):
            raise ValueError("sidecar mismatch: " + file)
    if data["status"] not in (PASS, VIOLATION):
        raise ValueError("no completed check")
    s = Spec.model_validate(data["spec"])
    fresh = verify(s, data["ptx"], synthetic=data["synthetic"])
    for key in (
        "schema",
        "source_code",
        "ptx_sha256",
        "projection",
        "assumptions",
        "status",
        "extra",
    ):
        if fresh.get(key) != data[key]:
            raise ValueError("evidence mismatch: " + key)
    if "build" in data and data["build"]["hashes"]["roles.ptx"] != data["ptx_sha256"]:
        raise ValueError("build hash mismatch")
    for side in ("source", "target"):
        saved = data[side]
        new = fresh[side]
        for key in ("events", "model", "version", "smt2", "terminal"):
            if saved[key] != new[key]:
                raise ValueError("changed model or constraints")
        solver = z.Solver()
        solver.set(timeout=5000)
        solver.from_string(new["smt2"])
        if set(saved["states"]) != set(new["states"]):
            raise ValueError("state-set disagreement")
        if new["version"] == VERSION:
            events = source(s) if side == "source" else parse_ptx(s, data["ptx"])
            replay_versions(s, events, new["model"], saved["states"])
            continue
        for state, graph in saved["states"].items():
            conditions = []
            for reg, v in zip(s.regs, map(int, state.split(",")), strict=True):
                i = next(
                    i for i, e in enumerate(saved["events"]) if e["register"] == reg
                )
                conditions.append(
                    z.Bool(f"written_{i}")
                    == (v != s.memory[saved["events"][i]["address"]].initial)
                )
            if sorted(graph["sc"]) != sorted(new["states"][state]["sc"]):
                raise ValueError("invalid SC order")
            for j, i in enumerate(graph["sc"]):
                conditions.append(z.Int(f"rank_{i}") == j)
            if solver.check(*conditions) != z.sat:
                raise ValueError("invalid execution")
            # More than one SC order can realize an observation.
            for relation in ("po", "rf", "fr", "mo", "sw", "dependencies"):
                if graph[relation] != new["states"][state][relation]:
                    raise ValueError("invalid graph")
            edges = {tuple(e) for k in ("po", "sw") for e in graph[k]}
            if side == "target":
                edges.update(zip(graph["sc"], graph["sc"][1:]))
            for mid in range(len(saved["events"])):
                edges.update(
                    {(i, j) for i, k in edges if k == mid for h, j in edges if h == mid}
                )
            closure = graph["base" if side == "target" else "hb"]
            if len(edges) != len(closure) or edges != {tuple(e) for e in closure}:
                raise ValueError("invalid closure")
            solver.add(z.Not(z.And(*conditions[: len(s.regs)])))
        if solver.check() != z.unsat:
            raise ValueError("incomplete enumeration")
    if data["extra"]:
        core = data["exclusion"]["core"]
        check = z.Solver()
        check.set(timeout=5000)
        check.from_string(fresh["source"]["smt2"])
        values = dict(zip(s.regs, map(int, data["extra"][0].split(",")), strict=True))
        for i, e in enumerate(fresh["source"]["events"]):
            if e["register"] and f"obs_{i}" in core:
                check.add(
                    observation_constraint(s, fresh["source"], i, values[e["register"]])
                )
        if data["exclusion"]["result"] != "unsat" or check.check() != z.unsat:
            raise ValueError("invalid exclusion core")
    if data["extra"] and data["witness"] != data["target"]["states"][data["extra"][0]]:
        raise ValueError("witness mismatch")
    return {
        "replayed": True,
        "status": fresh["status"],
        "extra": fresh["extra"],
        "synthetic": data["synthetic"],
    }


def mutate_ptx(text, mutation):
    rules = {
        "drop-sc": (r"fence\.sc\.gpu;", ""),
        "lose-acquire": (r"ld\.acquire\.", "ld.relaxed."),
        "lose-release": (r"st\.release\.", "st.relaxed."),
        "narrow": (r"\.gpu\.b32", ".cta.b32"),
        "erase-store": (r"st\.release\.gpu\.b32\s+[^;]+;", ""),
        "bad-barrier": (r"ret;", "bar.sync 0; ret;"),
        "stronger-scope": (r"\.gpu\.b32", ".sys.b32"),
    }
    altered, n = re.subn(*rules[mutation], text)
    if not n:
        raise Unsupported("mutation not applicable")
    return altered
