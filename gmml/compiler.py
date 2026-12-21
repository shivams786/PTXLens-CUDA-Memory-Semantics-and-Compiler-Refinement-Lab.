import hashlib
import json
import re
import subprocess
from pathlib import Path

from .spec import ROOT


def emit(s, o, b):
    a = o.op
    ptr = f"x{list(s.memory).index(o.address)}" if o.address else ""
    dest = f"v{s.regs.index(o.dest)}" if o.dest else ""
    val = f"v{s.regs.index(o.value)}" if isinstance(o.value, str) else str(o.value)
    scope = "cuda::thread_scope_" + o.scope
    order = "cuda::memory_order_" + o.order
    if b == "cuda":
        if a == "fence":
            return f"cuda::atomic_thread_fence({order},{scope});"
        ref = f"cuda::atomic_ref<int,{scope}>(*{ptr})"
        if a == "cas":
            return f"int {dest}={o.expected}; {ref}.compare_exchange_strong({dest},{val},{order});"
        args = order if a == "load" else val + "," + order
        return (f"int {dest}=" if dest else "") + f"{ref}.{a}({args});"
    sc = {"thread": "cta", "block": "cta", "device": "gpu", "system": "sys"}[o.scope]
    if a in ("fence", "membar"):
        instr = (
            "membar." + {"cta": "cta", "gpu": "gl", "sys": "sys"}[sc]
            if a == "membar"
            else "fence." + ("sc" if o.order == "seq_cst" else "acq_rel") + "." + sc
        )
        return f'asm volatile("{instr};" ::: "memory");'
    # CUDA 13.3 Atomics ABI. Keep the leading fence in the same asm block.
    prefix = ""
    semantics = o.order
    if semantics == "seq_cst":
        prefix = f"fence.sc.{sc}; "
        semantics = {"load": "acquire", "store": "relaxed"}[a]
    space = s.memory[o.address].address_space
    addr = (
        f'"r"((unsigned)__cvta_generic_to_shared({ptr}))'
        if space == "shared"
        else f'"l"(__cvta_generic_to_global({ptr}))'
    )
    inst = {
        "store": "st",
        "load": "ld",
        "exchange": "atom",
        "fetch_add": "atom",
        "cas": "atom",
        "red": "red",
    }[a]
    suffix = {
        "exchange": ".exch.b32",
        "fetch_add": ".add.u32",
        "cas": ".cas.b32",
        "red": ".add.u32",
    }.get(a, ".b32")
    inputs = [addr]
    operands = "%0, [%1]" if dest else "[%0]"
    if a == "cas":
        inputs.append(f'"r"((int){o.expected})')
        operands += ", %2"
    if a != "load":
        operands += f", %{len(inputs) + bool(dest)}"
        inputs.append(f'"r"((int){val})')
    output = f'"=r"({dest})' if dest else ""
    return (
        (f"int {dest}; " if dest else "")
        + f'asm volatile("{prefix}{inst}.{semantics}.{sc}.{space}{suffix} {operands};" : {output} : {",".join(inputs)} : "memory");'
    )


def uniform_sb(s, b):
    """Factor mirrored SB roles into one instruction stream without changing orders."""
    if len(s.threads) != 2 or len(s.memory) != 2 or s.shared:
        raise ValueError("uniform dispatch requires mirrored global SB")
    left, right = [t.operations for t in s.threads]
    if [o.op for o in left] not in (["store", "load"], ["store", "fence", "load"]):
        raise ValueError("uniform dispatch requires store, optional fence, load")
    if (
        [o.address for o in left if o.address] != list(s.memory)
        or [o.address for o in right if o.address] != list(reversed(s.memory))
        or len(left) != len(right)
    ):
        raise ValueError("SB roles must mirror memory order")
    for a, c in zip(left, right):
        if (a.op, a.order, a.scope, a.value) != (c.op, c.order, c.scope, c.value):
            raise ValueError("uniform SB operations must match")
    lines = ["int* own=role?x1:x0; int* peer=role?x0:x1;"]
    lines.extend(emit(s, o, b).replace("x0", "own").replace("x1", "peer") for o in left)
    return lines + ["row.r[role]=v0;"]


def generate(specs, b, layout="compact", uniform=False):
    if layout not in ("compact", "adjacent", "separated"):
        raise ValueError("invalid layout")
    step = 32 if layout == "separated" else 1
    code = []
    configs = []
    for s in specs:
        s.supports(b)
        if layout != "compact" and (s.shared or len(s.memory) != 2):
            raise ValueError("padded layouts require two global locations")
        p = s.experiment.placement
        roles = len(s.threads)
        stride = {
            "same_warp": 1,
            "same_block": 2,
            "different_warps": 32,
            "different_blocks": 0,
        }[p]
        name = "kernel_" + s.name
        idx = "blockIdx.x" if stride else f"blockIdx.x/{roles}"
        role = f"threadIdx.x/{stride}" if stride else f"blockIdx.x%{roles}"
        code.append(
            f"__global__ void {name}(Row* rows,unsigned seed,unsigned delay){{ int i={idx},role={role}; Row& row=rows[i];"
        )
        for j, m in enumerate(s.memory.values()):
            if m.address_space == "shared":
                # Keep distinct words out of the same vector access. On sm_86
                # ptxas otherwise fuses the two MP operations into LDS/STS.64.
                code.append(
                    f"__shared__ __align__(16) int sh{j}; if(!threadIdx.x) sh{j}=row.x[{j}]; int* x{j}=&sh{j};"
                )
            else:
                code.append(f"int* x{j}=&row.x[{j * step}];")
        if s.shared:
            code.append("__syncthreads();")
        code.append(f"if(role>={roles} || threadIdx.x!=role*{stride}) return;")
        code.append(
            "if(delay){unsigned h=(i+seed)*2654435761u+role*2246822519u; __nanosleep((h^(h>>16))%(delay+1));}"
        )
        code.append(
            'unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm) :: "memory");'
        )
        if uniform:
            code.extend(uniform_sb(s, b))
        else:
            code.append("switch(role){")
            for t in s.threads:
                code.append(f"case {t.id}:{{")
                code.extend(emit(s, o, b) for o in t.operations)
                for o in t.operations:
                    if o.dest:
                        j = s.regs.index(o.dest)
                        code.append(f"row.r[{j}]=v{j};")
                code.append("break;}")
            code.append("}")
        code.append("row.sm[role]=sm;row.done[role]=1;}")
        init = ("," + "0," * (step - 1)).join(str(m.initial) for m in s.memory.values())
        configs.append(
            f"{{{roles},{len(s.regs)},{stride},Row{{{{{init}}}}},[](Row*p,int n,int block,unsigned seed,unsigned d){{{name}<<<n*{1 if stride else roles},block>>>(p,seed,d);}}}}"
        )
    code.append("const std::vector<Config> configs={" + ",\n".join(configs) + "};")
    template = (ROOT / "runtime.cu").read_text()
    template = template.replace("GMML_WORDS", "8" if layout == "compact" else "48")
    return template.replace("// GENERATED", "\n".join(code))


def capture(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=60).strip()


def arch_default():
    return (
        capture("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader")
        .splitlines()[0]
        .replace(".", "")
    )


def binary_hash(path):
    return hashlib.sha256((path / "lab").read_bytes()).hexdigest()


def compile_specs(
    specs, b, arch=None, opt=3, inspect=None, layout="compact", uniform=False
):
    return compile_source(generate(specs, b, layout, uniform), arch, opt, inspect)


def compile_source(source, arch=None, opt=3, inspect=None):
    """Build a generated lab harness with the standard cache and inspection tools."""
    arch = arch or arch_default()
    if not re.fullmatch(r"\d{2,3}", arch) or int(arch) < 70 or opt not in range(4):
        raise ValueError("invalid architecture or optimization")
    version = capture("nvcc", "--version")
    args = [
        "nvcc",
        "-std=c++20",
        f"-arch=sm_{arch}",
        f"-O{opt}",
        f"-Xptxas=-O{opt}",
        "-lineinfo",
        "lab.cu",
    ]
    key = hashlib.sha256((source + version + str(args)).encode()).hexdigest()
    path = Path("build") / key
    path.mkdir(parents=True, exist_ok=True)
    (path / "lab.cu").write_text(source)

    def run(cmd, out):
        with (path / "commands.jsonl").open("a") as f:
            print(json.dumps([version, cmd]), file=f)
        with (path / out).open("w") as f:
            r = subprocess.run(
                cmd,
                check=False,
                cwd=path,
                stdout=f,
                stderr=subprocess.PIPE,
                text=True,
                timeout=300,
            )
        (path / (out + ".log")).write_text(r.stderr)
        if r.returncode:
            raise RuntimeError(r.stderr or str(cmd))

    fingerprint = path / "lab.sha256"
    if (
        not (path / "lab").is_file()
        or not fingerprint.is_file()
        or fingerprint.read_text().strip() != binary_hash(path)
    ):
        run(args + ["-Xptxas=-v", "-o", "lab.tmp"], "compile")
        (path / "lab.tmp").replace(path / "lab")
        fingerprint.write_text(binary_hash(path) + "\n")
    if inspect:
        if inspect in ("all", "ptx"):
            run(args + ["-ptx", "-o", "lab.ptx"], "ptx")
        if inspect in ("all", "sass"):
            run(["cuobjdump", "--dump-sass", "lab"], "lab.sass")
            run(args + ["-cubin", "-o", "lab.cubin"], "cubin")
            run(["nvdisasm", "lab.cubin"], "disassembly.txt")
        summary = {
            "registers": re.findall(
                r"Used \d+ registers", (path / "compile.log").read_text()
            )
        }
        from collections import Counter

        for ext in ("ptx", "sass"):
            file = path / ("lab." + ext)
            if file.exists():
                summary[ext] = dict(
                    Counter(
                        re.findall(
                            r"(?i)\b(?:LD[CGSL]?|ST[GSL]?|ATOM[EGS]*|RED[EGS]*|FENCE|MEMBAR|BAR)(?:\.\w+)*\b",
                            file.read_text(),
                        )
                    )
                )
        (path / "summary.json").write_text(json.dumps(summary, indent=2))
    return path
