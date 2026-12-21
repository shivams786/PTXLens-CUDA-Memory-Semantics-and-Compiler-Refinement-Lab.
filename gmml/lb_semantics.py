"""Independent four-event derivations for the reviewed LB_dependency only.

No Z3, CAT, GPU observations, or shared event enumerator. Initialization
precedes both roles, which access two distinct device-scoped atomic words.
A=Rx, B=Wy(A), C=Ry, D=Wx(1). There are no other application events.
"""

from itertools import permutations, product


def cuda_candidates():
    """C++20 relaxed read selection, one modification after init per word."""
    # N4861 [intro.races]. No synchronizes-with edge between these roles.
    hb = {("A", "B"), ("C", "D")}
    hb.update((init, e) for init in ("Ix", "Iy") for e in "ABCD")
    mo = {("Ix", "D"), ("Iy", "B")}
    for x, y in product(("Ix", "D"), ("Iy", "B")):
        reads = ((x, "A"), (y, "C"))
        if any((read, write) in hb for write, read in reads):
            continue
        # Write-read coherence: no later modification happens before the read.
        if any((w, v) in mo and (v, r) in hb for w, r in reads for v in ("D", "B")):
            continue
        # Values are grounded in initialization and D, never guessed from a cycle.
        values = {"Ix": 0, "Iy": 0, "D": 1}
        values["A"] = values[x]
        values["B"] = values["A"]
        values["C"] = values[y]
        yield {
            "tuple": f"{values['A']},{values['C']}",
            "rf": [list(edge) for edge in reads],
        }


def ptx_candidates():
    """PTX 9.3 §§8.9-8.10, exhaustive local SC orders for x and y."""
    # Initialization is implicit at the start of each order. A read before
    # the sole noninitial write has a from-read edge to it.
    base = {("A", "B"), ("C", "D")}
    for x, y in product(("AD", "DA"), ("CB", "BC")):
        communication = {tuple(x), tuple(y)}
        obs = communication & {("D", "A"), ("B", "C")}
        # One observation followed by base, without transitive closure.
        causal = base | {(w, b) for w, r in obs for a, b in base if a == r}
        if any((v, u) in causal for u, v in communication):
            continue
        val = {"D": 1}
        for order in (x, y):
            word = 0
            for e in order:
                if e in "AC":
                    val[e] = word
                else:
                    word = val["A"] if e == "B" else val["D"]
        yield {
            "tuple": f"{val['A']},{val['C']}",
            "x": x,
            "y": y,
            "causal": sorted(a + b for a, b in causal),
            "support": sorted(a + b for a, b in obs | {("A", "B")}),
        }


def interleavings():
    """Enumerate linearizations of A before B and C before D."""
    for order in permutations("ABCD"):
        if order.index("A") > order.index("B") or order.index("C") > order.index("D"):
            continue
        x = y = 0
        for event in order:
            if event == "A":
                a = x
            elif event == "B":
                y = a
            elif event == "C":
                c = y
            else:
                x = 1
        yield {"order": "".join(order), "tuple": f"{a},{c}"}
