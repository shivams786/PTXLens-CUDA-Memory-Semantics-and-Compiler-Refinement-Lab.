"""Finite PTX 9.3 checker independent of CAT, test names, targets and measurements."""

from itertools import combinations, permutations, product

from .spec import Op, Spec

ISA = "https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#memory-consistency-model"

# Topology only. The production adapter additionally pins each reviewed digest.
FORMS = {
    "Wx Ry/Wy Rx": "SB",
    "Rx Wy/Ry Wx": "LB",
    "Wx Wy/Ry Rx": "MP",
    "Wx/Wy/Rx Ry/Ry Rx": "IRIW",
    "Wx/Rx Wy/Ry Rx": "WRC",
    "Wx/Rx Ry/Wy Rx": "RWC",
    "Wx Rx": "CO.thread",
    "Wx/Rx Rx": "CO.rr",
    "Wx Wx/Rx Rx": "CO.ww",
    "Rx Wx/Rx Wx": "CO.rw",
    "Ax/Ax": "RMW.add",
    "Ex Ey/Ay Ax": "MP.shared_rmw",
    "Ex/Ex": "RMW.exchange",
    "Cx/Cx": "RMW.compare",
    "Dx/Rx": "RMW.red",
    "Wx Wy/Ay/Ry Rx": "RMW.sequence",
}
SYMBOL = {
    "load": "R",
    "store": "W",
    "fetch_add": "A",
    "exchange": "E",
    "cas": "C",
    "red": "D",
}


def shape(s: Spec):
    s.supports("ptx")
    if not set(s.memory) <= {"x", "y"} or any(
        m.initial != 0 or m.type != "int32" for m in s.memory.values()
    ):
        raise ValueError("requires zero-initialized int32 x and optional y")
    if any(
        o.scope == "block" and s.experiment.placement == "different_blocks"
        for o in s.ops
    ):
        raise ValueError("scope excludes a role")
    if len(s.ops) > 8 or sum(o.address is None for o in s.ops) > 2:
        raise ValueError("outside bounded catalog")
    pattern = "/".join(
        " ".join(SYMBOL[o.op] + o.address for o in t.operations if o.address)
        for t in s.threads
    )
    family = FORMS.get(pattern)
    if not family:
        raise ValueError("unsupported event topology")
    if family == "MP.shared_rmw":
        # Each reader adds zero, preserving the value but creating a new version.
        if not s.shared or any(
            o.scope != "block"
            or (o.order, o.value)
            != (("release", 1) if o.op == "exchange" else ("acquire", 0))
            for o in s.ops
        ):
            raise ValueError("unsupported shared RMW control")
        return family
    for o in s.ops:
        if isinstance(o.value, str):
            if not (family == "LB" and o.address == "y" and o.value == s.regs[0]):
                raise ValueError("unsupported dependency")
        elif o.value is not None and o.value not in (1, 2):
            raise ValueError("unsupported operand")
        if o.op in ("cas", "red", "fetch_add", "exchange") and (
            o.order != "relaxed" or o.expected not in (None, 0)
        ):
            raise ValueError("unsupported atomic semantics")
    return family


def closure(edges, n):
    result = set(edges)
    for k in range(n):
        inbound = [a for a, b in result if b == k]
        outbound = [b for a, b in result if a == k]
        result.update(product(inbound, outbound))
    return result


def local_choices(ops, program):
    # 8.10.3 and 8.10.5: enumerate serial histories independently at each
    # location. An RMW consumes the current version and updates it in one step.
    # Distinguish equal values from different stores by their event indices.
    domains = []
    for addr in ("x", "y"):
        events = [i for i, o in enumerate(ops) if o.address == addr]
        domains.append(
            [
                seq
                for seq in permutations(events)
                if all((b, a) not in program for a, b in combinations(seq, 2))
            ]
        )
    for histories in product(*domains):
        regs = {}
        reads = set()
        conflicts = set()
        for seq in histories:
            value = 0
            writer = None
            writes = set()
            for i in seq:
                o = ops[i]
                if o.op != "store":
                    if writer is not None:
                        reads.add((writer, i))
                    if o.dest:
                        regs[o.dest] = value
                if o.op == "load" or (o.op == "cas" and value != o.expected):
                    continue
                writes.add(i)
                writer = i
                v = regs[o.value] if isinstance(o.value, str) else o.value
                value = value + v if o.op in ("fetch_add", "red") else v
            conflicts.update(
                (a, b) for a, b in combinations(seq, 2) if a in writes or b in writes
            )
        yield regs, reads, conflicts, histories


def enumerate_ptx(s: Spec):
    shape(s)
    # Independently expand the CUDA 13.3 ABI before deriving program order.
    ops, owner = [], []
    for thread in s.threads:
        for op in thread.operations:
            if op.order == "seq_cst" and op.address:
                ops.append(Op(op="fence", order="seq_cst", scope=op.scope))
                owner.append(thread.id)
                op = op.model_copy(
                    update={"order": "relaxed" if op.op == "store" else "acquire"}
                )
            ops.append(op)
            owner.append(thread.id)
    n = len(ops)
    po = {(a, b) for a, b in combinations(range(n), 2) if owner[a] == owner[b]}
    fences = {i for i, o in enumerate(ops) if o.op in ("fence", "membar")}
    sc = sorted(i for i in fences if ops[i].order == "seq_cst")

    if len(sc) > 6:
        raise ValueError("outside SC fence enumeration bound")
    orders = [
        order
        for order in permutations(sc)
        if not any((b, a) in po for a, b in combinations(order, 2))
    ]

    # Bounds include impossible values so coherence and atomicity exclusions
    # remain visible, including the two old values of competing increments.
    def domain(a):
        high = max(
            [0]
            + [
                o.value if isinstance(o.value, int) else 1
                for o in ops
                if o.address == a and o.op in ("store", "cas", "exchange")
            ]
        )
        return range(
            1
            + high
            + sum(
                o.value for o in ops if o.address == a and o.op in ("fetch_add", "red")
            )
        )

    decisions = {v: [] for v in product(*(domain(o.address) for o in ops if o.dest))}
    for regs, rf, conflicts, histories in local_choices(ops, po):
        values = tuple(regs[r] for r in s.regs)
        # Only an RMW can be both a reader and a writer. Follow its old
        # value to the head of an observation chain (8.9.2).
        obs = closure(rf, n)
        sync = set()
        for w, r in obs:
            # The backend emits acq_rel for one-sided fences, SC for membar.
            left = {i for i in fences if (i, w) in po}
            right = {i for i in fences if (r, i) in po}
            if ops[w].order == "release":
                left.add(w)
            if ops[r].order == "acquire":
                right.add(r)
            sync.update((a, b) for a in left for b in right if owner[a] != owner[b])
        for order in orders:
            base = closure(po | sync | set(combinations(order, 2)), n)
            causal = base | {(a, c) for a, b in obs for x, c in base if x == b}
            reason = None
            if any(a == b for a, b in base):
                reason = "cyclic base causality"
            else:
                for a, b in sorted(conflicts):
                    if (b, a) in causal:
                        reason = (
                            f"causality {b} before {a} contradicts local memory history"
                        )
                        break
            decisions[values].append(
                {
                    "fence_order": list(order),
                    "histories": histories,
                    "rejection": reason,
                }
            )
    for choices in decisions.values():
        if not choices:
            choices.append(
                {"rejection": "no consistent local history or register value"}
            )
    return decisions


def permitted(decisions):
    return {
        v
        for v, choices in decisions.items()
        if any(c["rejection"] is None for c in choices)
    }
