"""Bounded PTX projection for the reviewed catalog. This is not a complete ISA model."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

from .herd import observation
from .oracle import formal, target, witnesses
from .ptx_reference import ISA, enumerate_ptx, permitted, shape
from .runner import key
from .spec import ROOT

CASES = {
    family + "_" + variant
    for family, variants in {
        "SB": "relaxed ar fences one_fence membar different_blocks same_warp different_warps",
        "MP": "ar relaxed cross_release different_blocks same_warp different_warps release_fence acquire_fence paired block system shared mixed fences",
        "IRIW": "relaxed ar fences",
        "LB": "relaxed ar fences dependency",
        "WRC": "relaxed ar fences transitive",
        "RWC": "relaxed ar fences",
        "CO": "rr ww rw thread",
        "RMW": "exchange add compare red release_sequence",
    }.items()
    for variant in variants.split()
    + (["seq_cst"] if family not in ("CO", "RMW") else [])
}


# Keep diagnostic controls separate from campaign membership and oracle rules.
CONTROLS = {
    "MP_shared_rmw": "c2dc65f42268602608ca58965d60ff8769e55ef2c8a76a2d1fbfade12b7ab593",
}


def translate(s):
    digest = (
        json.loads((ROOT / "rules.json").read_text()).get(s.name)
        if s.name in CASES
        else CONTROLS.get(s.name)
    )
    if digest != s.digest:
        raise ValueError("outside reviewed PTX catalog")
    shape(s)
    init = [a + "=0;" for a in s.memory]
    for t in s.threads:
        if any(o.op == "cas" for o in t.operations):
            init.append(f"expected{t.id}=0;")
    lines = [f"C {s.name}", "{" + " ".join(init) + "}"]
    conditions = []
    for t in s.threads:
        args = [f"atomic_int *{a}" for a in s.memory]
        if any(o.op == "cas" for o in t.operations):
            args.append(f"int *expected{t.id}")
        lines.append(f"P{t.id} (" + ", ".join(args) + ") {")
        for o in t.operations:
            order = "memory_order_" + o.order
            if o.order == "seq_cst" and o.op in ("load", "store"):
                lines.append("  atomic_thread_fence(memory_order_seq_cst);")
                order = (
                    "memory_order_acquire" if o.op == "load" else "memory_order_relaxed"
                )
            if o.op == "store":
                lines.append(
                    f"  atomic_store_explicit({o.address}, {o.value}, {order});"
                )
            elif o.op == "load":
                lines.append(
                    f"  int {o.dest} = atomic_load_explicit({o.address}, {order});"
                )
            elif o.op in ("fence", "membar"):
                fence = "seq_cst" if o.order == "seq_cst" else "acq_rel"
                lines.append(f"  atomic_thread_fence(memory_order_{fence});")
            elif o.op in ("exchange", "fetch_add", "red"):
                fn = "exchange" if o.op == "exchange" else "fetch_add"
                lines.append(
                    f"  int {o.dest or 'discard'} = atomic_{fn}_explicit({o.address}, {o.value}, {order});"
                )
            elif o.op == "cas":
                # Herd's C frontend takes a pointer to expected. Each private
                # cell is initialized to zero and yields the observed old value.
                lines.append(
                    f"  int ok = atomic_compare_exchange_strong_explicit({o.address},expected{t.id},{o.value},{order},{order});"
                )
                lines.append(f"  int {o.dest} = *expected{t.id};")
            else:
                raise ValueError("unsupported event")
            if o.dest:
                conditions.append(f"{t.id}:{o.dest}={s.outcome_of_interest[o.dest]}")
        lines.append("}")
    lines.append("exists (" + " /\\ ".join(conditions) + ")")
    return "\n".join(lines) + "\n"


def herd_states(raw, s):
    """Decode complete Herd7 state rows in specification register order."""
    blocks = re.findall(
        r"^States (\d+)\n(.*?)^(?:Ok|No)\s*$", raw, re.MULTILINE | re.DOTALL
    )
    if len(blocks) != 1:
        raise ValueError("missing or ambiguous Herd states")
    count, body = blocks[0]
    registers = [f"{t.id}:{o.dest}" for t in s.threads for o in t.operations if o.dest]
    states = set()
    for line in body.splitlines():
        fields = [field.strip() for field in line.split(";") if field.strip()]
        pairs = [field.split("=") for field in fields]
        if len(pairs) != len(registers) or any(len(pair) != 2 for pair in pairs):
            raise ValueError("invalid Herd row")
        values = dict(pairs)
        if set(values) != set(registers) or any(
            not re.fullmatch(r"-?[0-9]+", v) for v in values.values()
        ):
            raise ValueError("unexpected Herd register or value")
        state = tuple(int(values[k]) for k in registers)
        if state in states:
            raise ValueError("duplicate Herd state")
        states.add(state)
    if len(states) != int(count):
        raise ValueError("Herd state count mismatch")
    return states


def validate_states(s, raw):
    decisions = enumerate_ptx(s)
    expected = permitted(decisions)
    # Independent source-language check before comparing the lowered PTX.
    check_source = len(s.threads) == 1 or all(o.order == "seq_cst" for o in s.ops)
    if check_source and witnesses(s.model_dump_json(by_alias=True)) != expected:
        raise ValueError(f"{s.name} source interleavings disagree with PTX")
    actual = herd_states(raw, s)
    if actual != expected:
        raise ValueError(
            f"{s.name} PTX disagreement: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}"
        )
    # Check the printed condition too. Two different predicates may both be allowed.
    terms = [
        f"{t.id}:{o.dest}={s.outcome_of_interest[o.dest]}"
        for t in s.threads
        for o in t.operations
        if o.dest
    ]
    expected_condition = "Condition exists (" + " /\\ ".join(terms) + ")"
    if [line for line in raw.splitlines() if line.startswith("Condition ")] != [
        expected_condition
    ]:
        raise ValueError("Herd condition disagrees with the specification")
    label = observation(raw, s.name)
    if label != ("allowed" if target(s) in actual else "forbidden"):
        raise ValueError("Herd predicate disagrees with register states")
    return (
        label,
        sorted(key(v) for v in actual),
        {key(v): c for v, c in decisions.items()},
    )


def check_pair(s, record=None, output=Path("build/formal")):
    text = translate(s)
    if record and (record["backend"] != "ptx" or record["sha256"] != s.digest):
        raise ValueError("expected matching PTX record")
    info = formal()
    if not info["tool"]:
        return info
    model = ROOT / "ptx-pairs.cat"
    output.mkdir(parents=True, exist_ok=True)
    litmus = output / (s.name + ".litmus")
    litmus.write_text(text)

    def run(*args):
        proc = subprocess.run(
            [info["tool"], *args],
            timeout=60,
            text=True,
            capture_output=True,
            check=True,
        )
        if proc.stderr.strip():
            raise ValueError(proc.stderr)
        return proc.stdout

    version = run("-version").strip()
    raw = run("-model", model, litmus)
    (output / (s.name + ".herd")).write_text(raw)
    label, states, choices = validate_states(s, raw)
    info.update(
        model="GMML PTX catalog",
        version="3",
        tool_version=version,
        raw=raw,
        spec_sha256=s.digest,
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        litmus_sha256=hashlib.sha256(litmus.read_bytes()).hexdigest(),
        outcome=target(s),
        classification=label,
        states=states,
        reference_choices=choices,
        reference=ISA,
        reason="Exact register states match a separate PTX ISA 9.3 enumerator for this reviewed case. No general ISA or hardware guarantee.",
    )
    if record:
        hits = record["counts"].get(key(target(s)), 0)
        unexpected = {
            k: v for k, v in record["counts"].items() if v and k not in states
        }
        info.update(
            hits=hits,
            valid=record["valid"],
            unexpected=unexpected,
            alert=bool(unexpected),
        )
    (output / (s.name + ".json")).write_text(json.dumps(info, indent=2))
    return info
