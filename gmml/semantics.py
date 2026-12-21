"""Finite bounded event models. See docs/research/semantics.md."""

import json
import time
from dataclasses import asdict, dataclass
from itertools import combinations

from .spec import ROOT, Spec


@dataclass(frozen=True)
class Event:
    role: int
    kind: str
    address: str | None
    order: str
    scope: str
    register: str | None = None
    value: int | str | None = None


@dataclass(frozen=True)
class CompareEvent(Event):
    expected: int = 0


class Unsupported(ValueError):
    pass


SPECIAL = {
    "CO_thread": "isolated thread, relaxed operations only",
    "LB_dependency": "direct load-to-store copy, acyclic data and reads-from",
    "MP_shared": "same CTA, initialized dynamic shared words at byte offsets 0 and 16",
    "RMW_red": "CUDA counterpart only: fetch_add with old value discarded",
    "SB_membar": "CUDA counterpart only: device SC fence on sm_70 or later",
}


def special(s):
    if (
        s.name in SPECIAL
        and json.loads((ROOT / "rules.json").read_text())[s.name] == s.digest
    ):
        return SPECIAL[s.name]
    return None


def cuda_operation(o):
    # Only called after source() has checked the two pinned PTX-only cases.
    if o.op in ("membar", "red"):
        return o.model_copy(update={"op": "fence" if o.op == "membar" else "fetch_add"})
    return o


def source(s: Spec) -> list[Event]:
    s = Spec.model_validate(s.model_dump(by_alias=True))
    reviewed = special(s)
    if not reviewed:
        s.supports("cuda")
    if (s.shared and not reviewed) or len(s.ops) > 10 or len(s.regs) > 6:
        raise Unsupported("requires global, <=10 operations and <=6 reads")
    events = []
    orders = {o.order for o in s.ops if o.address}
    if "seq_cst" in orders and any(o.order != "seq_cst" for o in s.ops):
        raise Unsupported("mixed SC accesses")
    for t in s.threads:
        for original in t.operations:
            o = cuda_operation(original)
            if not reviewed and (
                o.op not in ("store", "load", "fence", "fetch_add", "exchange", "cas")
                or isinstance(o.value, str)
                or o.scope == "thread"
            ):
                raise Unsupported(
                    "requires constant operands and inclusive non-thread scopes"
                )
            args = (t.id, o.op, o.address, o.order, o.scope, o.dest, o.value)
            events.append(
                CompareEvent(*args, o.expected) if o.op == "cas" else Event(*args)
            )
    return events


def compatible(s: Spec, e: Event) -> bool:
    if e.scope == "thread":
        return len(s.threads) == 1
    return e.scope in ("device", "system") or (
        e.scope == "block" and s.experiment.placement != "different_blocks"
    )


def solve(s: Spec, events: list[Event], model: str, timeout: int = 5000) -> dict:
    try:
        import z3 as z
    except ImportError as exc:
        raise Unsupported("Z3 unavailable, install the research extra") from exc

    if (
        model not in ("cuda", "ptx")
        or len(events) > 20
        or not all(compatible(s, e) for e in events)
    ):
        raise Unsupported("event bound or scope")
    if not 1 <= timeout <= 120000:
        raise ValueError("timeout must be 1..120000 ms")
    from .versions import enumerate_versions, needs_versions

    if needs_versions(s):
        return enumerate_versions(s, events, model, timeout)
    start = time.monotonic()
    solver = z.Solver()
    ids = range(len(events))
    po = {(i, j) for i, j in combinations(ids, 2) if events[i].role == events[j].role}
    stores = {e.address: i for i, e in enumerate(events) if e.kind == "store"}
    reads = {e.register: i for i, e in enumerate(events) if e.kind == "load"}
    read_ids = list(reads.values())
    if set(reads) != set(s.regs) or len(set(stores)) != sum(
        e.kind == "store" for e in events
    ):
        raise Unsupported("event correspondence")
    bits = {r: z.Bool(f"written_{r}") for r in read_ids}
    # Coherence order has one noninitial write at most. A bit selects the rf edge.
    edges = {}
    sw = {}
    fr = {}
    rf = {}

    def edge(rel, a, b, cond):
        rel[a, b] = z.Or(rel[a, b], cond) if (a, b) in rel else cond

    for a, b in po:
        edge(edges, a, b, z.BoolVal(True))
    fences = [i for i, e in enumerate(events) if e.kind == "fence"]
    sc = [i for i, e in enumerate(events) if e.order == "seq_cst"]
    rank = {i: z.Int(f"rank_{i}") for i in sc}
    if sc:
        solver.add(z.Distinct(*rank.values()))
        for x in rank.values():
            solver.add(x >= 0, x < len(sc))
    for i, j in combinations(sc, 2):
        if model == "ptx":
            edge(edges, i, j, rank[i] < rank[j])
            edge(edges, j, i, rank[j] < rank[i])
    coherence = {}
    for r, bit in bits.items():
        w = stores.get(events[r].address)
        if w is None:
            solver.add(z.Not(bit))
            continue
        rf[w, r] = bit
        fr[r, w] = z.Not(bit)
        coherence[w, r] = bit
        coherence[r, w] = z.Not(bit)
        # Release/acquire operations and fence patterns spanning this observation.
        left = [
            i
            for i in fences
            if (i, w) in po and events[i].order in ("release", "acq_rel", "seq_cst")
        ]
        right = [
            i
            for i in fences
            if (r, i) in po and events[i].order in ("acquire", "acq_rel", "seq_cst")
        ]
        if events[w].order in ("release", "seq_cst"):
            left.append(w)
        if events[r].order in ("acquire", "seq_cst"):
            right.append(r)
        for a in left:
            for b in right:
                if events[a].role != events[b].role:
                    edge(sw, a, b, bit)
                    edge(edges, a, b, bit)
    for r in read_ids:
        for t in read_ids:
            if r != t and events[r].address == events[t].address:
                coherence[r, t] = z.And(z.Not(bits[r]), bits[t])
    # Warshall closure uses immutable symbolic expressions.
    for k in ids:
        incoming = [(i, c) for (i, j), c in edges.items() if j == k]
        outgoing = [(j, c) for (i, j), c in edges.items() if i == k]
        for i, a in incoming:
            for j, b in outgoing:
                edge(edges, i, j, z.And(a, b))
    for (i, j), c in edges.items():
        if i == j:
            solver.add(z.Not(c))
        if model == "cuda" and i in rank and j in rank:
            solver.add(z.Implies(c, rank[i] < rank[j]))
    for (i, j), c in coherence.items():
        solver.add(z.Not(z.And(c, edges.get((j, i), False))))
        if model == "cuda":
            before = [a for a in sc if a == i or (a in fences and (a, i) in po)]
            after = [b for b in sc if b == j or (b in fences and (j, b) in po)]
            for a in before:
                for b in after:
                    solver.add(z.Implies(c, rank[a] < rank[b]))
    # PTX observation followed by base causality on the same location.
    if model == "ptx":
        for (w, r), c in rf.items():
            for (t, v), f in fr.items():
                if w == v:
                    solver.add(z.Not(z.And(c, f, edges.get((r, t), False))))
    initial = solver.sexpr() + "\n(check-sat)\n"
    states = {}
    while True:
        remaining = timeout - int((time.monotonic() - start) * 1000)
        if remaining < 1:
            raise TimeoutError("enumeration deadline")
        solver.set(timeout=remaining)
        status = solver.check()
        if status == z.unknown:
            raise TimeoutError(solver.reason_unknown())
        if status == z.unsat:
            break
        m = solver.model()

        def yes(expr, assignment=m):
            return z.is_true(assignment.eval(expr, model_completion=True))

        def active(rel):
            return [[a, b] for (a, b), c in rel.items() if yes(c)]

        values = []
        init_rf = []
        for name in s.regs:
            r = reads[name]
            a = events[r].address
            if yes(bits[r]):
                values.append(events[stores[a]].value)
            else:
                init_rf.append(["init:" + a, r])
                values.append(s.memory[a].initial)
        k = ",".join(map(str, values))
        states[k] = {
            "po": sorted(map(list, po)),
            "rf": init_rf + active(rf),
            "fr": active(fr),
            "mo": [["init:" + a, w] for a, w in stores.items()],
            "sw": active(sw),
            "hb" if model == "cuda" else "base": active(edges),
            "sc": sorted(
                sc, key=lambda i, assignment=m: assignment.eval(rank[i]).as_long()
            ),
            "dependencies": [],
        }
        solver.add(z.Or(*[bit != yes(bit) for bit in bits.values()]))
    if not states:
        raise Unsupported("empty execution model")
    return {
        "model": model,
        "version": "single-writer-1",
        "events": [asdict(e) for e in events],
        "solver": z.get_version_string(),
        "smt2": initial,
        "states": states,
        "terminal": "unsat after blocking each reads-from assignment",
        "seconds": time.monotonic() - start,
    }


def dot(graph: dict) -> str:
    lines = ["digraph execution {"]
    for name in ("po", "rf", "fr", "mo", "sw", "dependencies"):
        for a, b in graph[name]:
            lines.append(f'  "{a}" -> "{b}" [label="{name}"];')
    return "\n".join([*lines, "}"])
