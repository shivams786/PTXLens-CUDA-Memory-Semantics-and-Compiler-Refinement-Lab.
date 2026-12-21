"""Targeted, separately accounted LB probes and controls for one GPU."""

import re
import subprocess
from pathlib import Path

from .compiler import binary_hash, capture, compile_source, emit
from .oracle import witnesses
from .pairs import check_pair, herd_states
from .probes import digest, save
from .runner import key, parse
from .spec import ROOT, read

TARGET = "LB_dependency"
# The first four preserve the tested x/y events. The other three are controls.
KINDS = (
    "adjacent",
    "separated",
    "late_address",
    "long_address",
    "independent",
    "two_copies",
    "writer_first",
)
CONFIGS = [(kind, cross) for cross in (False, True) for kind in KINDS]
BATCH = 32768
TRIALS = ((137, 0), (911, 512))


def program(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    s = read(TARGET)
    if kind == "independent":
        s.ops[1].value = 1
    elif kind == "two_copies":
        s.ops[3].value = "r1"
    elif kind == "writer_first":
        s.threads[1].operations.reverse()
    return s


def harness(backend):
    if backend not in ("cuda", "ptx"):
        raise ValueError(backend)
    kernels = []
    configs = []
    for kind, cross in CONFIGS:
        s = program(kind)
        name = "lb_" + kind + ("_blocks" if cross else "_warps")
        y = 1 if kind == "adjacent" else 32
        # Each active lane owns one role of a distinct row. Adjacent CTAs or
        # two whole warps share a group of 32 rows. No waiting for other CTAs.
        group = "blockIdx.x/2" if cross else "blockIdx.x"
        role = "blockIdx.x%2" if cross else "threadIdx.x/32"
        lines = [
            f"""extern "C" __global__ void {name}(Row* rows,int n,unsigned seed,unsigned skew){{
        unsigned group={group}, role={role};
        unsigned i=group*32+(threadIdx.x%32);
        if(i>=n) return;
        Row& row=rows[i];
        int* x0=&row.x[0]; int* x1=&row.x[{y}];
        unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        unsigned offset=0;
        unsigned h=(group+seed)*2654435761u;
        if(skew && role==(h>>31)) __nanosleep(1+(h%skew));
        if(!role){{"""
        ]
        for j, t in enumerate(s.threads):
            if j:
                lines.append("}else{")
            if j and kind == "late_address":
                # Immutable, zero-filled scratch, outside x/y. Keep the multiply
                # chain opaque to the C++ optimizer and check the offset at exit.
                lines.append("""offset=(unsigned)row.x[7];
                #pragma unroll
                for(int k=0;k<32;k++) asm volatile("mul.lo.u32 %0,%0,1664525;" : "+r"(offset));
                x1+=offset&1u;""")
            if j and kind == "long_address":
                # A chain of constant multiplications can be folded by ptxas.
                # A zero-preserving nonlinear recurrence keeps the address late.
                lines.append("""offset=(unsigned)row.x[7];
                #pragma unroll
                for(int k=0;k<32;k++) asm volatile("mad.lo.u32 %0,%0,%0,%0;" : "+r"(offset));
                x1+=offset>>31;""")
            for o in t.operations:
                lines.append(emit(s, o, backend))
                if j and kind == "writer_first" and o.op == "store":
                    lines.append("__nanosleep(2000);")
            lines.append(f"row.r[{j}]=v{j};")
        lines.append("} row.sm[role]=sm; row.done[role]=(offset==0); }")
        kernels.append("\n".join(lines))
        grid = "2*((n+31)/32)" if cross else "(n+31)/32"
        configs.append(f"""{{2,2,{0 if cross else 32},Row{{}},[](Row* rows,int n,int block,unsigned seed,unsigned skew){{
            if(block!={32 if cross else 64}) throw std::runtime_error("wrong LB block");
            {name}<<<{grid},block>>>(rows,n,seed,skew);
        }}}}""")
    kernels.append("const std::vector<Config> configs={" + ",\n".join(configs) + "};")
    return (
        (ROOT / "runtime.cu")
        .read_text()
        .replace("GMML_WORDS", "48")
        .replace("// GENERATED", "\n".join(kernels))
    )


def run_gpu(out, n):
    if not 1 <= n <= 10_000_000:
        raise ValueError("trial size")
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "n": n,
        "batch": BATCH,
        "devices": capture(
            "nvidia-smi",
            "--query-gpu=name,driver_version,compute_cap",
            "--format=csv,noheader",
        ),
        "nvcc": capture("nvcc", "--version"),
        "builds": {},
        "runs": [],
    }
    for b in ("cuda", "ptx"):
        code = harness(b)
        path = compile_source(code, inspect="all")
        print(b, path, flush=True)
        binary = binary_hash(path)
        data["builds"][b] = {
            "source": digest(code.encode()),
            "binary": binary,
            "sass": digest((path / "lab.sass").read_bytes()),
        }
        for index, (kind, cross) in enumerate(CONFIGS):
            s = program(kind)
            s.experiment.placement = "different_blocks" if cross else "different_warps"
            for seed, skew in ((0, 0), *TRIALS):
                size = n if seed else min(BATCH, n)
                args = [
                    str(path / "lab"),
                    *map(
                        str,
                        [
                            index,
                            size,
                            BATCH,
                            32 if cross else 64,
                            seed,
                            skew,
                            64,
                            "verify",
                        ],
                    ),
                ]
                p = subprocess.run(
                    args, check=True, text=True, capture_output=True, timeout=120
                )
                r = parse(p.stdout, s, size)
                if (
                    r["valid"] != size
                    or r["invalid"]
                    or r["fallback_batches"]
                    or r["reduced_batches"] != (size + BATCH - 1) // BATCH
                ):
                    raise ValueError((kind, r))
                if not seed:
                    continue
                row = {
                    k: r[k]
                    for k in (
                        "counts",
                        "valid",
                        "invalid",
                        "reduced_batches",
                        "fallback_batches",
                        "same_sm",
                        "arch",
                        "launch_sync_ms",
                    )
                }
                row.update(
                    backend=b,
                    kind=kind,
                    placement=s.experiment.placement,
                    seed=seed,
                    skew=skew,
                )
                data["runs"].append(row)
                print(b, index, kind, seed, r["counts"], flush=True)
                save(out / "trials.json", data)
        if binary_hash(path) != binary:
            raise ValueError("binary changed")
    return data


LOGICAL = ("separated", "independent", "two_copies", "writer_first")


def litmus(kind):
    # Deliberately construct these independently of emit() and of the
    # catalog translator. The address and timing variants project to separated.
    if kind not in LOGICAL:
        raise ValueError(kind)
    first = "1" if kind == "independent" else "r0"
    second = "r1" if kind == "two_copies" else "1"
    load = "int r1 = atomic_load_explicit(y, memory_order_relaxed);"
    store = f"atomic_store_explicit(x, {second}, memory_order_relaxed);"
    a, b = (store, load) if kind == "writer_first" else (load, store)
    return f"""C Study_{kind}
{{x=0; y=0;}}
P0 (atomic_int *x, atomic_int *y) {{
  int r0 = atomic_load_explicit(x, memory_order_relaxed);
  atomic_store_explicit(y, {first}, memory_order_relaxed);
}}
P1 (atomic_int *x, atomic_int *y) {{
  {a}
  {b}
}}
exists (0:r0=1 /\\ 1:r1=1)
"""


def decode(kind, model, raw):
    if (
        kind == "two_copies"
        and model == "c11_orig.cat"
        and re.search(r"^0:r0=(S\d+); 1:r1=\1;$", raw, re.MULTILINE)
    ):
        # Unresolved symbolic fixed point. Never coerce to zero or classify it.
        return None
    return sorted(map(key, herd_states(raw, program(kind))))


def models(out):
    checked = check_pair(read(TARGET), output=out / "catalog")
    tool = checked["tool"]
    if not tool:
        raise RuntimeError("Herd7 required")
    lib = Path(capture(tool, "-libdir"))
    data = {"herd": checked["tool_version"], "catalog": checked["states"], "cases": {}}
    for kind in LOGICAL:
        path = out / f"{kind}.litmus"
        path.write_text(litmus(kind))
        results = {}
        for model in (
            ROOT / "ptx-pairs.cat",
            lib / "sc.cat",
            lib / "c11_orig.cat",
            lib / "rc11.cat",
        ):
            p = subprocess.run(
                [tool, "-model", model, path],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            if p.stderr.strip():
                raise ValueError(p.stderr)
            results[model.name] = {
                "sha256": digest(model.read_bytes()),
                "raw": p.stdout,
                "states": decode(kind, model.name, p.stdout),
            }
        data["cases"][kind] = {"litmus": litmus(kind), "models": results}
        print(kind, {m: r["states"] for m, r in results.items()}, flush=True)
    save(out / "models.json", data)
    return data


def validate_models(data):
    from .herd import observation
    from .ptx_reference import enumerate_ptx, permitted

    if set(data["cases"]) != set(LOGICAL):
        raise ValueError("missing logical case")
    expected = sorted(map(key, permitted(enumerate_ptx(read(TARGET)))))
    if data["catalog"] != expected:
        raise ValueError("catalog mismatch")
    for kind, case in data["cases"].items():
        rows = case["models"]
        if case["litmus"] != litmus(kind) or set(rows) != {
            "ptx-pairs.cat",
            "sc.cat",
            "rc11.cat",
            "c11_orig.cat",
        }:
            raise ValueError("model coverage")
        for name, result in rows.items():
            raw = result["raw"]
            states = decode(kind, name, raw)
            if (
                result["states"] != states
                or "Condition exists (0:r0=1 /\\ 1:r1=1)" not in raw
            ):
                raise ValueError("state mismatch")
            label = observation(raw, "Study_" + kind)
            if states is not None and (label == "allowed") != ("1,1" in states):
                raise ValueError("condition mismatch")
        sc = sorted(map(key, witnesses(program(kind).model_dump_json(by_alias=True))))
        if rows["sc.cat"]["states"] != sc:
            raise ValueError("SC interleaving mismatch")
        local = rows["ptx-pairs.cat"]
        if local["sha256"] != digest((ROOT / "ptx-pairs.cat").read_bytes()):
            raise ValueError("CAT changed")
        if kind == "separated" and local["states"] != expected:
            raise ValueError("projection mismatch")


def summarize(data, reference):
    from collections import Counter

    validate_models(reference)
    n = data["n"]
    if type(n) is not int or n <= 0 or data["batch"] != BATCH:
        raise ValueError("invalid trial sizes")
    pending = set()
    for b in ("cuda", "ptx"):
        if data["builds"][b]["source"] != digest(harness(b).encode()):
            raise ValueError("harness mismatch")
        for kind, cross in CONFIGS:
            for seed, skew in TRIALS:
                pending.add(
                    (
                        b,
                        kind,
                        "different_blocks" if cross else "different_warps",
                        seed,
                        skew,
                    )
                )
    hist = {kind: Counter() for kind in KINDS}
    for r in data["runs"]:
        identity = tuple(r[k] for k in ("backend", "kind", "placement", "seed", "skew"))
        if identity not in pending:
            raise ValueError("unknown or repeated trial")
        pending.remove(identity)
        kind = r["kind"]
        logical = kind if kind in LOGICAL else "separated"
        allowed = reference["cases"][logical]["models"]["ptx-pairs.cat"]["states"]
        counts = r["counts"]
        if (
            r["valid"] != n
            or r["invalid"]
            or sum(counts.values()) != n
            or not set(counts) <= set(allowed)
            or any(type(x) is not int or x <= 0 for x in counts.values())
            or r["fallback_batches"]
            or r["reduced_batches"] != (n + BATCH - 1) // BATCH
            or not 0 <= r["same_sm"] <= n
            or (r["placement"] == "different_warps" and r["same_sm"] != n)
        ):
            raise ValueError("unexpected tuple or accounting error")
        hist[kind].update(counts)
    if pending:
        raise ValueError("missing trials")
    return {kind: dict(c) for kind, c in hist.items()}
