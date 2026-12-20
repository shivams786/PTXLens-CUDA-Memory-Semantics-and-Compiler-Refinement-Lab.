"""Regenerate the reviewed examples. Tokens use address as suffix."""

import yaml

from gmml.spec import ROOT, Spec


def add(
    name,
    program,
    target,
    mode="relaxed",
    placement="same_block",
    scope="device",
    shared=False,
    backend="cuda",
):
    family, variant = name.split("_", 1)
    memory = {}
    threads = []
    n = 0
    for i, line in enumerate(program.split("/")):
        ops = []
        for tok in line.split():
            op = {
                "W": "store",
                "R": "load",
                "A": "fetch_add",
                "C": "cas",
                "E": "exchange",
                "D": "red",
                "F": "fence",
                "M": "membar",
            }[tok[0]]
            order = mode
            if mode == "ar":
                order = {"W": "release", "R": "acquire"}.get(tok[0], "acq_rel")
            if mode == "mixed":
                order = "relaxed"
            if tok[0] in "FM":
                order = {
                    "F": "seq_cst",
                    "Fa": "acquire",
                    "Fr": "release",
                    "M": "seq_cst",
                }[tok]
            elif tok.endswith("+"):
                order = "release" if op == "store" else "acquire"
            elif tok.endswith("-"):
                order = "relaxed"
            d = {
                "op": op,
                "order": order,
                "scope": ("block" if i == 0 else "device")
                if mode == "mixed"
                else scope,
            }
            if tok[0] not in "FM":
                a = tok[1]
                memory[a] = {
                    "type": "int32",
                    "initial": 0,
                    "address_space": "shared" if shared else "global",
                }
                d["address"] = a
                if op != "load":
                    d["value"] = "r0" if "@" in tok else 2 if "2" in tok else 1
                if op == "cas":
                    d["expected"] = 0
                if op != "store" and op != "red":
                    d["register"] = f"r{n}"
                    n += 1
            ops.append(d)
        threads.append({"id": i, "operations": ops})
    data = {
        "version": 1,
        "name": name,
        "description": f"{family} {variant.replace('_', ' ')}",
        "memory": memory,
        "threads": threads,
        "outcome_of_interest": {f"r{i}": int(c) for i, c in enumerate(target)},
        "experiment": {
            "placement": placement,
            "backend": backend,
            "seed": 42,
            "iterations": 100000,
        },
    }
    Spec.model_validate(data)
    path = ROOT / "litmus" / family.lower() / f"{variant}.yaml"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


for family, prog, target in [
    ("SB", "Wx Ry/Wy Rx", "00"),
    ("LB", "Rx Wy/Ry Wx", "11"),
    ("MP", "Wx Wy/Ry Rx", "10"),
    ("IRIW", "Wx/Wy/Rx Ry/Ry Rx", "1010"),
    ("WRC", "Wx/Rx Wy/Ry Rx", "110"),
    ("RWC", "Wx/Rx Ry/Wy Rx", "100"),
]:
    for mode in ("relaxed", "ar", "seq_cst"):
        add(f"{family}_{mode}", prog, target, mode)
    add(
        f"{family}_fences",
        "/".join(s.replace(" ", " F ") for s in prog.split("/")),
        target,
    )
    if family in ("SB", "MP"):
        for p in ("same_warp", "different_warps", "different_blocks"):
            add(f"{family}_{p}", prog, target, placement=p)
add("SB_one_fence", "Wx F Ry/Wy Rx", "00")
add("SB_membar", "Wx M Ry/Wy M Rx", "00", backend="ptx")
add("LB_dependency", "Rx Wy@/Ry Wx", "11")
add("MP_release_fence", "Wx Fr Wy/Ry+ Rx", "10")
add("MP_acquire_fence", "Wx Wy+/Ry Fa Rx", "10")
add("MP_paired", "Wx Fr Wy/Ry Fa Rx", "10")
for scope in ("block", "system"):
    add("MP_" + scope, "Wx Wy/Ry Rx", "10", "ar", scope=scope)
add("MP_shared", "Wx Wy/Ry Rx", "10", "ar", scope="block", shared=True)
add("MP_mixed", "Wx Wy+/Ry+ Rx", "10", "mixed")
add("MP_cross_release", "Wx Wy/Ry Rx", "10", "ar", placement="different_blocks")
add("WRC_transitive", "Wx+/Rx+ Wy+/Ry+ Rx-", "110")
add("CO_rr", "Wx/Rx Rx", "10")
add("CO_ww", "Wx Wx2/Rx Rx", "21")
add("CO_rw", "Rx Wx/Rx Wx2", "21")
add("RMW_exchange", "Ex/Ex2", "00")
add("RMW_add", "Ax/Ax", "00")
add("RMW_compare", "Cx/Cx2", "00")
add("RMW_red", "Dx/Rx", "1", backend="ptx")
add("RMW_release_sequence", "Wx Wy+/Ay/Ry+ Rx", "120")
add("CO_thread", "Wx Rx", "0", scope="thread")
