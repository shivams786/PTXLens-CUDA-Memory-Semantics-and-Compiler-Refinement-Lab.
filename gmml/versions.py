"""Bounded versioned global int32 executions, including atomic read-modify-write."""

from dataclasses import asdict
from itertools import combinations
from time import monotonic

from .semantics import Unsupported

VERSION = "versioned-2"
RMW = {"fetch_add", "exchange", "cas"}


def needs_versions(s):
    seen = set()
    for o in s.ops:
        if o.op in RMW or o.op == "red" or isinstance(o.value, str):
            return True
        if o.op == "store":
            if o.address in seen or o.value == s.memory[o.address].initial:
                return True
            seen.add(o.address)
    return False


def closure(edges, n, z):
    reach = dict(edges)
    for k in range(n):
        incoming = [(i, c) for (i, j), c in reach.items() if j == k]
        outgoing = [(j, c) for (i, j), c in reach.items() if i == k]
        for i, a in incoming:
            for j, b in outgoing:
                reach[i, j] = z.Or(reach.get((i, j), False), z.And(a, b))
    return reach


def signed(value):
    return (value.as_long() + 2**31) % 2**32 - 2**31


def encode(s, events, model):
    import z3 as z

    solver = z.Solver()
    n = len(events)
    ids = range(n)
    po = {(i, j) for i, j in combinations(ids, 2) if events[i].role == events[j].role}
    memory = [i for i, e in enumerate(events) if e.address is not None]
    reads = {e.register: i for i, e in enumerate(events) if e.register is not None}
    if set(reads) != set(s.regs) or len(reads) != sum(
        e.register is not None for e in events
    ):
        raise Unsupported("incomplete projection")
    pos = {i: z.Int(f"position_{i}") for i in memory}
    values = {i: z.BitVec(f"value_{i}", 32) for i in reads.values()}
    dependencies = []
    active = {}
    stored = {}
    for i in memory:
        e = events[i]
        if e.kind == "load":
            continue
        if e.kind == "fetch_add" and e.register is None:
            values[i] = z.BitVec(f"value_{i}", 32)
        if isinstance(e.value, str):
            origin = reads[e.value]
            if (origin, i) not in po or e.kind != "store":
                raise Unsupported("invalid data dependency")
            dependencies.append([origin, i])
            v = values[origin]
        else:
            v = z.BitVecVal(e.value, 32)
        active[i] = z.BoolVal(True)
        if e.kind == "fetch_add":
            v = values[i] + v
        if e.kind == "cas":
            success = values[i] == e.expected
            if model == "cuda":
                active[i] = success
            else:
                # ISA 9.3 atom.cas pseudocode assigns the prior value on failure.
                v = z.If(success, v, values[i])
        stored[i] = v

    # A per-word linearization is existential. RMWs occupy one position:
    # they read the last active predecessor and publish there atomically.
    rf, fr, mo, coherence, initial = {}, {}, {}, {}, {}
    for addr, loc in s.memory.items():
        local = [i for i in memory if events[i].address == addr]
        if not local:
            continue
        writers = [i for i in local if i in active]
        solver.add(z.Distinct(*[pos[i] for i in local]))
        for i in local:
            solver.add(pos[i] >= 0, pos[i] < len(local))
            for j in local:
                if (i, j) in po:
                    solver.add(pos[i] < pos[j])
            if i not in values:
                continue
            earlier = {w: z.And(active[w], pos[w] < pos[i]) for w in writers if w != i}
            initial[i] = z.Not(z.Or(*earlier.values()))
            solver.add(z.Implies(initial[i], values[i] == loc.initial))
            for w, pre in earlier.items():
                rf[w, i] = z.And(
                    pre,
                    *[
                        z.Implies(before, pos[v] < pos[w])
                        for v, before in earlier.items()
                        if v != w
                    ],
                )
                solver.add(z.Implies(rf[w, i], values[i] == stored[w]))
                fr[i, w] = z.And(active[w], pos[i] < pos[w])
        for i in local:
            for j in local:
                if i == j:
                    continue
                if i in active and j in active:
                    mo[i, j] = z.And(active[i], active[j], pos[i] < pos[j])
                # Pure reads of the same version need not be ordered.
                distinct = z.Or(
                    active.get(i, False),
                    active.get(j, False),
                    *[
                        z.And(active[w], pos[i] < pos[w], pos[w] < pos[j])
                        for w in writers
                        if w not in (i, j)
                    ],
                )
                coherence[i, j] = z.And(pos[i] < pos[j], distinct)

    # Only a successful source RMW can extend a release sequence.
    # Each intermediate vertex of an rf path must both read and write.
    if dependencies:
        # No self-justifying copies. Do not include independent po edges here.
        data_rf = closure(
            {**rf, **{(i, j): z.BoolVal(True) for i, j in dependencies}}, n, z
        )
        for i in ids:
            if (i, i) in data_rf:
                solver.add(z.Not(data_rf[i, i]))
    obs = closure(rf, n, z)
    sync = {}
    fences = [i for i, e in enumerate(events) if e.kind == "fence"]
    releases = {"release", "acq_rel", "seq_cst"}
    acquires = {"acquire", "acq_rel", "seq_cst"}
    for (w, r), observed in obs.items():
        left = [f for f in fences if (f, w) in po and events[f].order in releases]
        right = [f for f in fences if (r, f) in po and events[f].order in acquires]
        if events[w].order in releases:
            left.append(w)
        if events[r].order in acquires:
            right.append(r)
        if model == "ptx":
            left.extend(
                i
                for i in active
                if (i, w) in po
                and events[i].address == events[w].address
                and events[i].order in releases
            )
            right.extend(
                i
                for i in values
                if (r, i) in po
                and events[i].address == events[r].address
                and events[i].order in acquires
            )
        for i in left:
            for j in right:
                if events[i].role != events[j].role:
                    sync[i, j] = z.Or(sync.get((i, j), False), observed)
    rank = {i: z.Int(f"rank_{i}") for i, e in enumerate(events) if e.order == "seq_cst"}
    edges = {pair: z.BoolVal(True) for pair in po}
    edges.update(sync)
    if rank:
        solver.add(z.Distinct(*rank.values()))
        for v in rank.values():
            solver.add(v >= 0, v < len(rank))
        if model == "ptx":
            for i, first in rank.items():
                for j, second in rank.items():
                    if i != j:
                        edges[i, j] = z.Or(edges.get((i, j), False), first < second)
    reach = closure(edges, n, z)
    for (i, j), c in reach.items():
        if i == j:
            solver.add(z.Not(c))
        elif model == "cuda" and i in rank and j in rank:
            solver.add(z.Implies(c, rank[i] < rank[j]))
    for (i, j), c in coherence.items():
        solver.add(z.Not(z.And(c, reach.get((j, i), False))))
        if model == "cuda":
            before = [a for a in rank if a == i or (a in fences and (a, i) in po)]
            after = [b for b in rank if b == j or (b in fences and (j, b) in po)]
            for a in before:
                for b in after:
                    solver.add(z.Implies(c, rank[a] < rank[b]))
        else:
            for (w, r), c0 in obs.items():
                if w == j:
                    solver.add(z.Not(z.And(c, c0, reach.get((r, i), False))))

    def graph(m):
        def yes(condition):
            return z.is_true(m.eval(condition, model_completion=True))

        def selected(rel):
            return [[i, j] for (i, j), cond in rel.items() if yes(cond)]

        return {
            "positions": {str(i): m.eval(x).as_long() for i, x in pos.items()},
            "po": sorted(map(list, po)),
            "rf": [
                ["init:" + events[i].address, i] for i, c in initial.items() if yes(c)
            ]
            + selected(rf),
            "mo": [
                ["init:" + events[i].address, i] for i, c in active.items() if yes(c)
            ]
            + selected(mo),
            "fr": selected(fr),
            "sw": selected(sync),
            "hb" if model == "cuda" else "base": selected(reach),
            "sc": sorted(rank, key=lambda i: m.eval(rank[i]).as_long()),
            "writes": {
                str(i): signed(m.eval(stored[i])) for i, c in active.items() if yes(c)
            },
            "dependencies": dependencies,
        }

    return solver, [values[reads[k]] for k in s.regs], graph


def enumerate_versions(s, events, model, timeout):
    import z3 as z

    start = monotonic()
    solver, outputs, graph = encode(s, events, model)
    text = solver.sexpr() + "\n(check-sat)\n"
    states = {}
    while True:
        remaining = timeout - int(1000 * (monotonic() - start))
        if remaining <= 0:
            raise TimeoutError("version enumeration deadline")
        solver.set(timeout=remaining)
        status = solver.check()
        if status == z.unknown:
            raise TimeoutError(solver.reason_unknown())
        if status == z.unsat:
            break
        m = solver.model()
        vals = [signed(m.eval(x)) for x in outputs]
        states[",".join(map(str, vals))] = graph(m)
        solver.add(z.Or(*[x != v for x, v in zip(outputs, vals, strict=True)]))
    if not states:
        raise Unsupported("empty execution model")
    return {
        "model": model,
        "version": VERSION,
        "events": [asdict(e) for e in events],
        "solver": z.get_version_string(),
        "smt2": text,
        "states": states,
        "terminal": "unsat after blocking every projected tuple",
        "seconds": monotonic() - start,
    }


def replay_versions(s, events, model, states):
    import z3 as z

    solver, outputs, graph = encode(s, events, model)
    solver.set(timeout=5000)
    for state, g in states.items():
        observations = [
            x == v for x, v in zip(outputs, map(int, state.split(",")), strict=True)
        ]
        positions = [z.Int(f"position_{i}") == v for i, v in g["positions"].items()]
        ranks = [z.Int(f"rank_{i}") == j for j, i in enumerate(g["sc"])]
        if (
            solver.check(*observations, *positions, *ranks) != z.sat
            or graph(solver.model()) != g
        ):
            raise ValueError("invalid versioned graph")
        solver.add(z.Not(z.And(*observations)))
    if solver.check() != z.unsat:
        raise ValueError("incomplete version enumeration")
