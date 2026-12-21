"""Conservative witnesses and scoped rules, independent of observations."""

import json
import math
from functools import lru_cache

from .spec import ROOT, Spec


@lru_cache(maxsize=128)
def witnesses(raw):
    s = Spec.model_validate_json(raw)
    counts = [len(t.operations) for t in s.threads]
    if (
        math.factorial(sum(counts)) // math.prod(math.factorial(i) for i in counts)
        > 50000
    ):
        return None
    outcomes = set()

    def visit(pc, mem, r):
        if pc == counts:
            outcomes.add(tuple(r[k] for k in s.regs))
            return
        for i, t in enumerate(s.threads):
            if pc[i] == counts[i]:
                continue
            o = t.operations[pc[i]]
            p = pc.copy()
            p[i] += 1
            m = mem.copy()
            v = r.copy()
            if o.address:
                a = o.address
                old = m[a]
                if o.dest:
                    v[o.dest] = old
                val = r[o.value] if isinstance(o.value, str) else o.value
                if o.op in ("fetch_add", "red"):
                    m[a] = (old + val + 2**31) % 2**32 - 2**31
                elif o.op in ("exchange", "store") or (
                    o.op == "cas" and old == o.expected
                ):
                    m[a] = val
            visit(p, m, v)

    visit([0] * len(counts), {a: l.initial for a, l in s.memory.items()}, {})
    return outcomes


def target(s):
    return tuple(s.outcome_of_interest[k] for k in s.regs)


def classify(s, b, out):
    out = tuple(out)

    def result(status, reason, source="test-specific"):
        return {
            "outcome": out,
            "classification": status,
            "model": source,
            "version": "GMML rules 2",
            "assumptions": "Aligned int32, inclusive scopes, distinct storage, no external writers",
            "reference": "https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model"
            if b == "ptx"
            else "https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html",
            "confidence": "high"
            if status in ("allowed", "forbidden")
            else "unresolved",
            "explanation": reason,
        }

    try:
        s.supports(b)
    except ValueError as e:
        return result("unsupported", str(e))
    if len(out) != len(s.regs) or any(
        type(v) != int or not -(2**31) <= v < 2**31 for v in out
    ):
        return result("outside model assumptions", "not an int32 register tuple")
    # A constant-only location cannot yield a value outside its own writes.
    # Check each register directly, even above the Cartesian enumeration cap.
    for v, op in zip(out, (o for o in s.ops if o.dest)):
        writes = [w for w in s.ops if w.address == op.address and w.value is not None]
        if any(
            w.op in ("red", "fetch_add") or isinstance(w.value, str) for w in writes
        ):
            continue
        if v != s.memory[op.address].initial and all(v != w.value for w in writes):
            return result(
                "forbidden",
                "No initialization or write can supply this register value.",
                "Value provenance",
            )
    sc = witnesses(s.model_dump_json(by_alias=True))
    if sc is not None and out in sc:
        return result(
            "allowed",
            "A sequential interleaving respecting all program orders produces this tuple.",
        )
    if sc is not None and (len(s.memory) == 1 or len(s.threads) == 1):
        return result(
            "forbidden",
            "No coherent single-location or single-thread execution produces this tuple.",
            "Coherence",
        )
    model = "CUDA C++" if b == "cuda" else "PTX"
    if (
        sc is not None
        and all(o.order == "seq_cst" for o in s.ops)
        and (
            b == "cuda"
            or (
                all(o.op in ("load", "store") for o in s.ops)
                and json.loads((ROOT / "rules.json").read_text()).get(s.name)
                == s.digest
            )
        )
    ):
        return result(
            "forbidden",
            "No total order consistent with the SC operations produces this tuple.",
            model if b == "cuda" else "PTX via CUDA 13.3 SC ABI",
        )
    reviewed = json.loads((ROOT / "rules.json").read_text())
    if s.name == "LB_dependency" and reviewed.get(s.name) == s.digest:
        from .lb_semantics import cuda_candidates, ptx_candidates

        candidates = cuda_candidates if b == "cuda" else ptx_candidates
        allowed = any(row["tuple"] == f"{out[0]},{out[1]}" for row in candidates())
        verdict = result(
            "allowed" if allowed else "forbidden",
            "The independent store of 1 can supply the load of x and its dependent copy to y. Relaxed reads do not synchronize the roles. This bounded witness does not predict occurrence."
            if allowed
            else "The only noninitial write to y copies the observed value of x. The requested pair has no value source.",
            f"{model} bounded LB_dependency",
        )
        verdict["version"] = "GMML LB 1"
        return verdict
    if reviewed.get(s.name) == s.digest and out == target(s):
        n = s.name
        if n in (
            "MP_ar",
            "MP_block",
            "MP_shared",
            "MP_system",
            "MP_cross_release",
            "MP_mixed",
            "MP_release_fence",
            "MP_acquire_fence",
            "MP_paired",
            "MP_fences",
            "WRC_ar",
            "WRC_transitive",
            "WRC_fences",
        ) or (n == "RMW_release_sequence" and b == "cuda"):
            return result(
                "forbidden",
                "Reading the published flag establishes synchronization, transitively where applicable. The payload cannot then read its older initial value.",
                model,
            )
        if n in (
            "RMW_exchange",
            "RMW_add",
            "RMW_compare",
            "CO_rr",
            "CO_ww",
            "CO_rw",
            "CO_thread",
        ):
            return result(
                "forbidden",
                "Single-location coherence and indivisible RMWs require a consistent modification order. The requested reads contradict it.",
                model,
            )
        if b == "cuda" and n in (
            "SB_relaxed",
            "SB_ar",
            "SB_same_warp",
            "SB_different_warps",
            "SB_different_blocks",
            "SB_one_fence",
            "MP_relaxed",
            "MP_same_warp",
            "MP_different_warps",
            "MP_different_blocks",
        ):
            return result(
                "allowed",
                "No synchronizes-with edge forces the stale read to see the other thread's write. Independent per-location orders suffice here.",
                model,
            )
        if n == "SB_fences":
            return result(
                "forbidden",
                "Each initial read would require its own SC fence to precede the other SC fence, creating a cycle.",
                model,
            )
    return result("unknown", "No applicable reviewed rule or bounded SC witness.")


def formal():
    import shutil
    from pathlib import Path

    tool = shutil.which("herd7") or shutil.which(
        "herd7", path=str(Path.home() / ".opam/herdtools7/bin")
    )
    return {
        "tool": tool,
        "model": None,
        "version": None,
        "classification": "unsupported",
        "reason": "No external model selected. Use --catalog for reviewed PTX inputs."
        if tool
        else "Herd7 unavailable.",
    }
