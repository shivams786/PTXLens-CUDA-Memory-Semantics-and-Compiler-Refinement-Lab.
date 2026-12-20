"""Deterministic generation, structural coverage and model-relative transformations."""

import hashlib
import itertools
import json
import random
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache

from .oracle import target, witnesses
from .spec import ORDERS, Spec, catalog, read


def canonical(s: Spec) -> str:
    """Quotient by location/register bijections and role permutations, ignoring targets."""

    def encoding(threads):
        addresses = {}
        roles = []
        for thread in threads:
            regs = {}
            body = []
            for o in thread.operations:
                a = (
                    addresses.setdefault(o.address, len(addresses))
                    if o.address
                    else None
                )
                v = ["ref", regs[o.value]] if isinstance(o.value, str) else o.value
                if o.dest:
                    regs[o.dest] = len(regs)
                body.append([o.op, a, o.scope, o.order, v, o.expected])
            roles.append(body)
        locations = [
            [s.memory[a].initial, s.memory[a].address_space] for a in addresses
        ]
        return json.dumps([locations, roles], separators=(",", ":"))

    code = min(encoding(roles) for roles in itertools.permutations(s.threads))
    return hashlib.sha256(code.encode()).hexdigest()


def _scopes(shared: bool, placement: str) -> tuple[str, ...]:
    if shared:
        return ("block",)
    if placement == "different_blocks":
        return ("device", "system")
    return ("block", "device", "system")


def _draw(rng: random.Random, guided: bool, max_roles: int, max_ops: int) -> Spec:
    n = rng.randint(2, max_roles)
    placement = rng.choice(["same_warp", "different_warps", "different_blocks"])
    shared = placement != "different_blocks" and rng.randrange(4) == 0
    scopes = _scopes(shared, placement)
    locations = list("xyzw"[: rng.randint(1, n)])
    memory = {
        a: {"initial": 0, "address_space": "shared" if shared else "global"}
        for a in locations
    }
    threads = []
    outputs = {}
    for i in range(n):
        operations = []
        registers = []
        # A ring guarantees a cross-role communication opportunity. The independent
        # sampler instead selects the two addresses without coupling the roles.
        read_addr = locations[i % len(locations)] if guided else rng.choice(locations)
        write_addr = (
            locations[((i + 1) % n) % len(locations)]
            if guided
            else rng.choice(locations)
        )
        primary = [
            ("load", read_addr),
            (
                rng.choice(["store", "store", "exchange", "fetch_add", "cas"]),
                write_addr,
            ),
        ]
        required_load = primary[0]
        rng.shuffle(primary)
        ops = primary[:]
        for _ in range(rng.randint(0, max_ops - 2)):
            kind = rng.choice(
                ["load", "store", "fence", "exchange", "cas", "fetch_add"]
            )
            ops.insert(
                rng.randint(0, len(ops)),
                (kind, None if kind == "fence" else rng.choice(locations)),
            )
        # Reserve outputs for all primary loads, even beside identical extras.
        reserve = n - i
        for instruction in ops:
            kind, addr = instruction
            if instruction is required_load:
                reserve -= 1
            if len(outputs) >= 8 - reserve and kind not in ("store", "fence"):
                kind = "store"
            op = {
                "op": kind,
                "address": addr,
                "order": rng.choice(sorted(ORDERS[kind])),
                "scope": rng.choice(scopes),
            }
            if kind not in ("load", "fence"):
                op["value"] = (
                    rng.choice(registers)
                    if registers and rng.randrange(4) == 0
                    else rng.choice([1, 2])
                )
            if kind == "cas":
                op["expected"] = rng.choice([0, 1])
            if kind not in ("store", "fence"):
                reg = f"r{len(outputs)}"
                op["register"] = reg
                registers.append(reg)
                outputs[reg] = 0
            operations.append(op)
        threads.append({"id": i, "operations": operations})
    return Spec.model_validate(
        {
            "version": 1,
            "name": "Generated",
            "memory": memory,
            "threads": threads,
            "outcome_of_interest": outputs,
            "experiment": {"placement": placement},
        }
    )


def generate(
    count: int, seed: int, max_roles: int = 4, max_ops: int = 3, sm: int = 86
) -> Iterator[Spec]:
    """Yield exactly count distinct CUDA specs or signal the bounded search limit."""
    if not (
        1 <= count <= 100000 and 2 <= max_roles <= 4 and 2 <= max_ops <= 8 and sm >= 70
    ):
        raise ValueError(
            "require 1..100000 programs, 2..4 roles, 2..8 operations per role and SM70+"
        )
    rng = random.Random(seed)
    seen = set()
    for _ in range(10 * count):
        s = _draw(rng, True, max_roles, max_ops)
        identity = canonical(s)
        if identity not in seen:
            s.name = "G_" + identity[:24]
            seen.add(identity)
            yield s
            if len(seen) == count:
                return
    raise ValueError("unique candidate search budget exhausted")


def transformations(s: Spec) -> Iterator[tuple[str, Spec, str, list[int]]]:
    """Map transformed observations back to original register order."""

    def finish(name, data, relation="equivalent", mapping=None):
        data["name"] = "T_" + name + "_" + s.digest[:16]
        changed = Spec.model_validate(data)
        return (
            name,
            changed,
            relation,
            [changed.regs.index(mapping[r] if mapping else r) for r in s.regs],
        )

    data = s.model_dump(by_alias=True)
    regs = {r: f"z{i}" for i, r in enumerate(s.regs)}
    for t in data["threads"]:
        for o in t["operations"]:
            if o["register"]:
                o["register"] = regs[o["register"]]
            if isinstance(o["value"], str):
                o["value"] = regs[o["value"]]
    data["outcome_of_interest"] = {regs[k]: v for k, v in s.outcome_of_interest.items()}
    yield finish("registers", data, mapping=regs)
    data = s.model_dump(by_alias=True)
    names = {a: f"loc{i}" for i, a in enumerate(s.memory)}
    data["memory"] = {names[a]: v for a, v in data["memory"].items()}
    for t in data["threads"]:
        for o in t["operations"]:
            if o["address"]:
                o["address"] = names[o["address"]]
    yield finish("locations", data)
    if len(s.threads) > 1:
        data = s.model_dump(by_alias=True)
        data["threads"].reverse()
        for i, t in enumerate(data["threads"]):
            t["id"] = i
        yield finish("roles", data)
    if all(o.op in ("load", "store", "fence") for o in s.ops) and any(
        o.order != "seq_cst" for o in s.ops
    ):
        data = s.model_dump(by_alias=True)
        for t in data["threads"]:
            for o in t["operations"]:
                o["order"] = "seq_cst"
        yield finish("strengthen", data, "subset")
    if all(o.scope == "device" for o in s.ops) and not s.shared:
        data = s.model_dump(by_alias=True)
        for t in data["threads"]:
            for o in t["operations"]:
                o["scope"] = "system"
        yield finish("widen", data, "safety")


def check_transforms(s: Spec) -> list[dict]:
    """Finite SC regression filter only. Do not infer weak-memory equivalence."""
    source = witnesses(s.model_dump_json(by_alias=True))
    rows = []
    for name, changed, relation, projection in transformations(s):
        alt = witnesses(changed.model_dump_json(by_alias=True))
        row = {
            "name": name,
            "relationship": relation,
            "projection": projection,
            "model": "SC interleavings",
            "status": "unsupported",
        }
        if source is not None and alt is not None:
            mapped = {tuple(out[i] for i in projection) for out in alt}
            if relation == "safety":
                if target(s) in source:
                    rows.append({**row, "status": "inapplicable"})
                    continue
                ok = target(s) not in mapped
            elif relation == "subset":
                ok = mapped <= source
            else:
                ok = mapped == source
            row["status"] = "pass" if ok else "candidate"
        rows.append(row)
    return rows


def features(s: Spec) -> set[str]:
    """One deterministic round-robin SC witness with event-label abstractions."""
    memory = {k: v.initial for k, v in s.memory.items()}
    writers = {}
    registers = {}
    result = set()
    last = {}
    for operations in itertools.zip_longest(*(t.operations for t in s.threads)):
        for role, o in enumerate(operations):
            if o is None:
                continue
            label = f"{o.op}.{o.order}.{o.scope}"
            if role in last:
                result.add(f"po:{last[role]}>{label}")
            last[role] = label
            if o.address is None:
                continue
            a = o.address
            old = memory[a]
            previous, owner = writers.get(a, ("init", -1))
            context = (
                "initial" if owner < 0 else ("local" if owner == role else "remote")
            )
            if o.dest:
                registers[o.dest] = (old, label)
                result.add(f"rf:{context}:{previous}>{label}")
            if o.op == "load":
                continue
            if o.op == "cas" and old != o.expected:
                result.add(f"failed:{label}")
                continue
            value = o.value
            if isinstance(value, str):
                value, origin = registers[value]
                result.add(f"data:{origin}>{label}")
            memory[a] = (
                (old + value + 2**31) % 2**32 - 2**31
                if o.op in ("fetch_add", "red")
                else value
            )
            result.add(f"co:{context}:{previous}>{label}")
            writers[a] = (label, role)
    return result


def _mutate(s: Spec, rng: random.Random) -> Spec:
    data = s.model_dump(by_alias=True)
    t = rng.choice(data["threads"])
    op = rng.choice(t["operations"])
    op["order"] = rng.choice(sorted(ORDERS[op["op"]]))
    op["scope"] = rng.choice(_scopes(s.shared, s.experiment.placement))
    if op["address"] and rng.randrange(2):
        op["address"] = rng.choice(list(s.memory))
    return Spec.model_validate(data)


@lru_cache
def _catalog() -> tuple[Spec, ...]:
    return tuple(read(name) for name in catalog())


def fuzz(strategy: str, budget: int, seed: int, *, deduplicate: bool = True) -> dict:
    if (
        strategy not in ("random", "grammar", "fixed", "semantic-coverage")
        or not 1 <= budget <= 100000
    ):
        raise ValueError("unknown strategy or budget outside 1..100000")
    rng = random.Random(seed)
    members = []
    counts = Counter()
    syntax = set()
    seen = set()
    growth = []
    mutations = 0
    for i in range(budget):
        if strategy == "fixed":
            s = _catalog()[i % len(_catalog())]
        elif strategy == "semantic-coverage" and members and rng.randrange(2):
            s = _mutate(rng.choice(members)[0], rng)
            mutations += 1
        else:
            s = _draw(rng, strategy != "random", 4, 3)
        identity = canonical(s)
        if not deduplicate or identity not in seen:
            motifs = features(s)
            syntax.update((o.op, o.order, o.scope) for o in s.ops)
            if motifs - counts.keys():
                members.append((s, motifs))
                counts.update(motifs)
            seen.add(identity)
        growth.append(len(counts))
    corpus = []
    for s, motifs in members:
        if all(counts[m] > 1 for m in motifs):
            counts.subtract(motifs)
        else:
            data = s.model_dump(by_alias=True)
            if strategy != "fixed":
                data["name"] = "G_" + canonical(s)[:24]
            corpus.append(data)
    return {
        "strategy": strategy,
        "budget": budget,
        "seed": seed,
        "deduplicate": deduplicate,
        "unique": len(seen),
        "duplicates": budget - len(seen),
        "coverage": len(counts),
        "syntax": len(syntax),
        "growth": growth,
        "features": sorted(counts),
        "corpus": corpus,
        "mutations": mutations,
    }
