import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).parent
ORDERS = {
    "load": {"relaxed", "acquire", "seq_cst"},
    "store": {"relaxed", "release", "seq_cst"},
    "fence": {"acquire", "release", "acq_rel", "seq_cst"},
    "membar": {"seq_cst"},
    "red": {"relaxed", "release"},
}
for k in ("exchange", "fetch_add", "cas"):
    ORDERS[k] = {"relaxed", "release", "acquire", "acq_rel", "seq_cst"}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Location(Strict):
    type: Literal["int32"] = "int32"
    initial: int = Field(default=0, ge=-(2**31), lt=2**31)
    address_space: Literal["global", "shared"] = "global"


class Op(Strict):
    op: str
    address: str | None = None
    dest: str | None = Field(default=None, alias="register")
    value: int | str | None = None
    expected: int | None = None
    order: str
    scope: Literal["thread", "block", "device", "system"] = "device"


class Thread(Strict):
    id: int
    operations: list[Op] = Field(min_length=1, max_length=16)


class Experiment(Strict):
    iterations: int = Field(default=100000, gt=0, le=10**12)
    placement: Literal[
        "same_block", "same_warp", "different_warps", "different_blocks"
    ] = "same_block"
    backend: Literal["cuda", "ptx"] = "cuda"
    seed: int = Field(default=42, ge=0, lt=2**32)


class Spec(Strict):
    version: Literal[1]
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
    description: str = ""
    memory: dict[str, Location] = Field(min_length=1, max_length=8)
    threads: list[Thread] = Field(min_length=1, max_length=4)
    outcome_of_interest: dict[str, int]
    experiment: Experiment = Field(default_factory=Experiment)

    @property
    def ops(self):
        return [o for t in self.threads for o in t.operations]

    @property
    def regs(self):
        return [o.dest for o in self.ops if o.dest]

    @property
    def digest(self):
        return hashlib.sha256(
            json.dumps(self.model_dump(by_alias=True), sort_keys=True).encode()
        ).hexdigest()

    @property
    def shared(self):
        return any(m.address_space == "shared" for m in self.memory.values())

    @model_validator(mode="after")
    def check(self):
        cross = self.experiment.placement == "different_blocks"
        if cross and self.shared:
            raise ValueError("shared memory cannot span blocks")
        if any(not a for a in self.memory) or any(
            not -(2**31) <= v < 2**31 for v in self.outcome_of_interest.values()
        ):
            raise ValueError("invalid address or target")
        seen = set()
        for i, t in enumerate(self.threads):
            if t.id != i:
                raise ValueError("expected contiguous thread IDs")
            local = set()
            for o in t.operations:
                if o.order not in ORDERS.get(o.op, ()):
                    raise ValueError("invalid operation/order")
                if (cross and o.scope == "block") or (
                    o.scope == "thread" and len(self.threads) > 1
                ):
                    raise ValueError("scope excludes participants")
                if o.op in ("fence", "membar"):
                    if o.address is not None:
                        raise ValueError("fence address")
                elif o.address not in self.memory:
                    raise ValueError("unknown address")
                elif (
                    self.memory[o.address].address_space == "shared"
                    and o.scope != "block"
                ):
                    raise ValueError("shared requires block scope")
                if (o.op in ("store", "red", "exchange", "fetch_add", "cas")) != (
                    o.value is not None
                ) or (o.op == "cas") != (o.expected is not None):
                    raise ValueError("operand mismatch")
                if isinstance(o.value, str) and o.value not in local:
                    raise ValueError("undefined register dependency")
                if any(
                    isinstance(v, int) and not -(2**31) <= v < 2**31
                    for v in (o.value, o.expected)
                ):
                    raise ValueError("int32 overflow")
                if o.op in ("load", "exchange", "cas", "fetch_add"):
                    if not o.dest or o.dest in seen:
                        raise ValueError("missing or reused register")
                    local.add(o.dest)
                    seen.add(o.dest)
                elif o.dest is not None:
                    raise ValueError("unexpected register")
        if not 1 <= len(seen) <= 8 or set(self.outcome_of_interest) != seen:
            raise ValueError("specify all 1-8 outcome registers")
        self.supports(self.experiment.backend)
        return self

    def supports(self, backend):
        if backend not in ("cuda", "ptx"):
            raise ValueError("invalid backend")
        for o in self.ops:
            if backend == "cuda" and o.op in ("red", "membar"):
                raise ValueError("PTX-only instruction")
            if backend == "ptx":
                if o.scope == "thread" and (
                    len(self.threads) != 1
                    or o.op not in ("load", "store")
                    or o.order != "relaxed"
                ):
                    raise ValueError(
                        "PTX thread scope requires isolated relaxed loads/stores"
                    )
                if o.order == "seq_cst" and o.op not in (
                    "fence",
                    "membar",
                    "load",
                    "store",
                ):
                    raise ValueError("unsupported SC PTX RMW")

    def candidates(self):
        # Finite overapproximation. Arithmetic and data flow need a richer solver.
        if any(
            o.op in ("fetch_add", "red") or isinstance(o.value, str) for o in self.ops
        ):
            return None
        domains = [
            sorted(
                {self.memory[o.address].initial}
                | {
                    w.value
                    for w in self.ops
                    if w.address == o.address and w.value is not None
                }
            )
            for o in self.ops
            if o.dest
        ]
        import math

        if math.prod(map(len, domains)) > 4096:
            return None
        return list(itertools.product(*domains))


class Unique(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError("duplicate key")
        return result


@lru_cache
def catalog():
    return {
        p.parent.name.upper() + "_" + p.stem: p
        for p in sorted((ROOT / "litmus").glob("*/*.yaml"))
    }


def read(name):
    path = catalog().get(str(name), Path(name))
    return Spec.model_validate(yaml.load(path.read_text(), Loader=Unique))
