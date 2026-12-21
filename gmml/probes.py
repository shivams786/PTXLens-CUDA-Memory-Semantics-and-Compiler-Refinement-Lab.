"""Compile isolated role bodies. These are translation probes, never launched."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from .compiler import emit
from .semantics import (
    CompareEvent,
    Event,
    Unsupported,
    compatible,
    cuda_operation,
    source,
)
from .spec import Spec


class MappingError(ValueError):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=False, allow_nan=False)
    os.replace(f.name, path)


def render(s: Spec) -> str:
    source(s)
    args = ", ".join([f"int*x{i}" for i in range(len(s.memory))] + ["int*out"])
    lines = ["#include <cuda/atomic>"]
    if s.shared:
        args = "int*out"
        lines.append("extern __shared__ int words[];")
    for t in s.threads:
        lines.append(f'extern "C" __global__ void role{t.id}({args})' + "{")
        if s.shared:
            lines.extend(["int*x0=words;", "int*x1=words+4;"])
        lines.extend(emit(s, cuda_operation(o), "cuda") for o in t.operations)
        for o in t.operations:
            if o.dest:
                j = s.regs.index(o.dest)
                lines.append(f"out[{j}]=v{j};")
        lines.append("}")
    return "\n".join(lines) + "\n"


@lru_cache
def tool_hash(path, modified, size):
    return digest(Path(path).read_bytes())


def compile_probe(
    s, compiler="nvcc", opt=3, arch="86", root=Path("build/translation"), timeout=120
):
    code = render(s)
    if (
        compiler not in ("nvcc", "clang++")
        or opt not in range(4)
        or not re.fullmatch(r"[789]\d|1\d\d", arch)
        or not 1 <= timeout <= 600
    ):
        raise ValueError("invalid compiler configuration")
    tool = shutil.which(compiler)
    if not tool:
        return {
            "status": "compilation failure",
            "compiler": compiler,
            "diagnostic": "compiler unavailable",
        }
    try:
        version = subprocess.check_output(
            [tool, "--version"], text=True, timeout=10, stderr=subprocess.STDOUT
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "compiler": compiler,
            "status": "compilation failure",
            "diagnostic": f"version check failed: {exc}",
        }
    version = re.sub(r"(?m)^InstalledDir: .*", "InstalledDir: <compiler-bin>", version)
    toolkit = None
    common = [compiler, "-std=c++20", f"-O{opt}"]
    if compiler == "nvcc":
        common.extend([f"-arch=sm_{arch}", f"-Xptxas=-O{opt}", "-ptx"])
    else:
        common.extend(["--cuda-device-only", f"--cuda-gpu-arch=sm_{arch}", "-S"])
        # Match the toolkit selected by PATH for the NVCC comparison.
        nvcc = shutil.which("nvcc")
        if nvcc:
            candidate = Path(nvcc).resolve().parent.parent
            if (candidate / "include/cuda.h").is_file():
                toolkit = candidate
                common.append("--cuda-path=<cuda-root>")
                if (toolkit / "include/cccl/cuda/atomic").is_file():
                    common.extend(["-isystem", "<cuda-root>/include/cccl"])
    commands = [
        common + ["roles.cu", "-o", "roles.ptx"],
        ["ptxas", f"-arch=sm_{arch}", f"-O{opt}", "roles.ptx", "-o", "roles.cubin"],
        ["cuobjdump", "--dump-sass", "roles.cubin"],
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "NVCC_PREPEND_FLAGS",
            "NVCC_APPEND_FLAGS",
            "CPATH",
            "CPLUS_INCLUDE_PATH",
        }
    }
    tools = {}
    for cmd in commands:
        path = shutil.which(cmd[0])
        if path:
            stat = Path(path).stat()
            tools[cmd[0]] = tool_hash(path, stat.st_mtime_ns, stat.st_size)
    if toolkit:
        for relative in (
            "bin/nvcc",
            "include/cuda.h",
            "include/cccl/cuda/atomic",
            "nvvm/libdevice/libdevice.10.bc",
        ):
            dependency = toolkit / relative
            if dependency.is_file():
                st = dependency.stat()
                tools[relative] = tool_hash(str(dependency), st.st_mtime_ns, st.st_size)
    key = digest((code + version + json.dumps([commands, tools])).encode())
    folder = root / key
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "manifest.json"
    files = ["roles.cu", "roles.ptx", "roles.cubin", "roles.sass"]
    if manifest.exists():
        d = json.loads(manifest.read_text())
        if (
            d["status"] == "compiled"
            and d["commands"] == commands
            and all(
                (folder / f).is_file()
                and digest((folder / f).read_bytes()) == d["hashes"].get(f)
                for f in files
            )
            and (folder / "roles.cu").read_text() == code
        ):
            return {**d, "cached": True, "ptx": (folder / "roles.ptx").read_text()}
    (folder / "roles.cu").write_text(code)
    d = {
        "compiler": compiler,
        "version": version,
        "commands": commands,
        "tools": tools,
        "key": key,
        "arch": arch,
        "opt": opt,
        "logs": [],
        "status": "compilation failure",
        "hashes": {"roles.cu": digest(code.encode())},
    }
    start = time.monotonic()
    for cmd in commands:
        try:
            proc = subprocess.run(
                [arg.replace("<cuda-root>", str(toolkit)) for arg in cmd],
                cwd=folder,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
                env=env,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            d["diagnostic"] = str(exc)
            break
        d["logs"].append(
            {
                "exit": proc.returncode,
                "stderr": proc.stderr,
                "stdout": proc.stdout if cmd[0] != "cuobjdump" else "",
            }
        )
        if proc.returncode:
            d["diagnostic"] = (
                f"{cmd[0]} exited {proc.returncode}: " + proc.stderr.strip()[:1200]
            )
            break
        if cmd[0] == "cuobjdump":
            (folder / "roles.sass").write_text(proc.stdout)
    else:
        d.update(
            status="compiled",
            hashes={f: digest((folder / f).read_bytes()) for f in files},
        )
    d["seconds"] = time.monotonic() - start
    save(manifest, d)
    return {
        **d,
        "cached": False,
        "ptx": (folder / "roles.ptx").read_text() if d["status"] == "compiled" else "",
    }


def private_cas_init(statements, role, operations):
    """Recognize Clang's non-escaping, dead, private expected-value slot."""
    if not any(".local" in st for st in statements):
        return statements
    if len(operations) != 1 or operations[0].op != "cas" or operations[0].expected != 0:
        raise MappingError("unexpected local memory")
    compact = [re.sub(r"\s", "", st) for st in statements]
    depot = f"__local_depot{role}"
    if (
        compact[:3] != [f".local.align4.b8{depot}[4]", ".reg.b64%SP", ".reg.b64%SPL"]
        or compact.count(f"mov.b64%SPL,{depot}") != 1
    ):
        raise MappingError("unrecognized CAS private slot")
    base = compact.index(f"mov.b64%SPL,{depot}")
    slots = [
        (i, m[1])
        for i, st in enumerate(compact)
        if (m := re.fullmatch(r"add\.u64(%rd\d+),%SPL,0", st))
    ]
    if len(slots) != 1:
        raise MappingError("CAS slot address")
    i, reg = slots[0]
    if (
        i <= base
        or compact[i + 1 : i + 2] != [f"st.local.b32[{reg}],0"]
        or len(re.findall(re.escape(reg) + r"(?!\d)", ";".join(compact))) != 2
    ):
        raise MappingError("CAS slot escaped or changed")
    return [st for j, st in enumerate(statements) if j not in (0, 1, 2, base, i, i + 1)]


def parse_ptx(s: Spec, text: str) -> list[Event]:
    """Accept whole straight-line role modules. No implicit skip of statements."""
    source(s)
    text = re.sub(r"//[^\n]*", "", text).strip()
    header = re.match(
        r"\.version\s+9\.[23]\s+\.target\s+sm_([0-9]+)\s+\.address_size\s+64\s+", text
    )
    if not header or int(header[1]) < 70:
        raise Unsupported(
            "requires PTX ISA 9.2 or 9.3, SM 70 or later, 64-bit addresses"
        )
    text = text[header.end() :].strip()
    if s.shared:
        decl = re.match(
            r"\.extern\s+\.shared\s+\.align\s+(?:4|16)\s+\.b8\s+words\[\];", text
        )
        if not decl:
            raise MappingError("missing shared declaration")
        text = text[decl.end() :].strip()
        if re.search(r"cvta\.shared\.u64\s+%rd\d+,\s*%r\d+", text):
            raise MappingError("missing shared address widening")
        # Flatten only NVCC's exact lexical temporary used in the shared conversion.
        text = re.sub(
            r"\{\s*\.reg\s+\.b64\s+%tmp;\s*cvt\.u64\.u32\s+%tmp,\s*(%r\d+);\s*cvta\.shared\.u64\s+(%rd\d+),\s*%tmp;\s*\}",
            r"cvta.shared.u64 \2,\1;",
            text,
        )
    result = []
    for role, t in enumerate(s.threads):
        match = re.match(
            rf"\.visible\s+\.entry\s+role{role}\s*\(([^()]*)\)\s*\{{([^{{}}]*)\}}", text
        )
        if not match:
            raise MappingError("missing or complex role entry")
        args, body = match.groups()
        text = text[match.end() :].strip()
        params = [
            f"role{role}_param_{i}" for i in range(1 if s.shared else len(s.memory) + 1)
        ]
        # Clang emits generic pointer attributes. The caller must still
        # provide distinct naturally aligned int32 objects.
        param_text = re.sub(r"\s", "", args)
        if param_text not in {
            ",".join(prefix + p for p in params)
            for prefix in (".param.u64", ".param.u64.ptr.align1")
        }:
            raise MappingError("parameter layout")
        statements = [x.strip() for x in body.split(";")]
        if statements[-2:] != ["ret", ""]:
            raise Unsupported("unexpected control flow or missing return")
        statements = private_cas_init(statements, role, t.operations)
        pointers = {}
        raw_shared = {}
        shared_base = set()
        constants = {}
        loads = {}
        outputs = set()
        role_events = []
        for instruction in statements[:-2]:
            if re.fullmatch(r"\.reg\s+\.b(?:32|64)\s+%r[d]?<\d+>", instruction):
                continue
            parts = instruction.split(None, 1)
            op = parts[0] if parts else ""
            operands = re.sub(r"\s", "", parts[1]) if len(parts) > 1 else ""
            ptr = re.fullmatch(r"(%rd\d+),\[(\w+)\]", operands)
            if op in ("ld.param.u64", "ld.param.b64") and ptr and ptr[2] in params:
                raw_shared.pop(ptr[1], None)
                pointers[ptr[1]] = len(s.memory) if s.shared else params.index(ptr[2])
                continue
            cvt = re.fullmatch(r"(%rd\d+),(%rd\d+)", operands)
            if op == "cvta.to.global.u64" and cvt and cvt[2] in pointers:
                if s.shared and pointers[cvt[2]] != len(s.memory):
                    raise MappingError("shared converted to global")
                raw_shared.pop(cvt[1], None)
                pointers[cvt[1]] = pointers[cvt[2]]
                continue
            if s.shared:
                # Shared-space addresses remain unusable as generic pointers
                # until converted. Track byte offset 16 as word identity 1.
                wide = re.fullmatch(r"(%rd\d+),words", operands)
                if op == "mov.b64" and wide:
                    pointers.pop(wide[1], None)
                    raw_shared[wide[1]] = 0
                    continue
                if op == "cvta.shared.u64" and cvt and cvt[2] in raw_shared:
                    pointers[cvt[1]] = raw_shared[cvt[2]]
                    raw_shared.pop(cvt[1], None)
                    continue
                sym = re.fullmatch(r"(%r\d+),words", operands)
                if op == "mov.u32" and sym:
                    shared_base.add(sym[1])
                    constants.pop(sym[1], None)
                    loads.pop(sym[1], None)
                    continue
                base = re.fullmatch(r"(%rd\d+),(%r\d+)", operands)
                if op == "cvta.shared.u64" and base and base[2] in shared_base:
                    raw_shared.pop(base[1], None)
                    pointers[base[1]] = 0
                    continue
                offset = re.fullmatch(r"(%rd\d+),(%rd\d+),16", operands)
                if op == "add.s64" and offset and pointers.get(offset[2]) == 0:
                    raw_shared.pop(offset[1], None)
                    pointers[offset[1]] = 1
                    continue
                if op == "add.s64" and offset and raw_shared.get(offset[2]) == 0:
                    pointers.pop(offset[1], None)
                    raw_shared[offset[1]] = 1
                    continue
            literal = re.fullmatch(r"(%r\d+),(-?\d+)", operands)
            if op in ("mov.u32", "mov.b32") and literal:
                shared_base.discard(literal[1])
                constants[literal[1]] = (int(literal[2]) + 2**31) % 2**32 - 2**31
                loads.pop(literal[1], None)
                continue
            fence = re.fullmatch(
                r"fence\.(acquire|release|acq_rel|sc)\.(cta|gpu|sys)", op
            )
            scopes = {"cta": "block", "gpu": "device", "sys": "system"}
            if fence and not operands:
                role_events.append(
                    Event(
                        role,
                        "fence",
                        None,
                        "seq_cst" if fence[1] == "sc" else fence[1],
                        scopes[fence[2]],
                    )
                )
                continue
            store = re.fullmatch(r"\[(%rd\d+)(?:\+(\d+))?\],(%r\d+)", operands)
            if op in ("st.global.u32", "st.global.b32") and store:
                offset = int(store[2] or "0")
                if (
                    pointers.get(store[1]) != len(s.memory)
                    or offset % 4
                    or offset // 4 >= len(s.regs)
                    or store[3] not in loads
                ):
                    raise MappingError("unmapped output")
                name = s.regs[offset // 4]
                if name in outputs or loads[store[3]] != name:
                    raise MappingError("lost or swapped observation")
                outputs.add(name)
                continue
            atom = re.fullmatch(
                r"atom\.(add|exch|cas)\.(relaxed|acquire|release|acq_rel)\.(cta|gpu|sys)(?:\.global)?\.(s32|u32|b32)",
                op,
            )
            if atom:
                arguments = re.fullmatch(
                    r"(%r\d+),\[(%rd\d+)\],(%r\d+)(?:,(%r\d+))?", operands
                )
                kind = {"add": "fetch_add", "exch": "exchange", "cas": "cas"}[atom[1]]
                if (
                    not arguments
                    or (kind == "cas") != bool(arguments[4])
                    or (kind == "fetch_add") != (atom[4] in ("s32", "u32"))
                ):
                    raise MappingError("invalid atomic type or arity")
                idx = pointers.get(arguments[2], len(s.memory))
                if (
                    idx >= len(s.memory)
                    or arguments[3] not in constants
                    or (arguments[4] and arguments[4] not in constants)
                ):
                    raise MappingError("unresolved atomic input")
                addr = list(s.memory)[idx]
                val = constants[arguments[4] or arguments[3]]
                expected_value = constants[arguments[3]] if kind == "cas" else None
                mapped = sum(e.kind != "fence" for e in role_events)
                expected = [o for o in t.operations if o.address]
                if mapped >= len(expected):
                    raise MappingError("extra atomic operation")
                o = cuda_operation(expected[mapped])
                if (o.op, o.address, o.value, o.expected) != (
                    kind,
                    addr,
                    val,
                    expected_value,
                ):
                    raise MappingError("atomic operand mismatch")
                constants.pop(arguments[1], None)
                loads.pop(arguments[1], None)
                if o.dest:
                    loads[arguments[1]] = o.dest
                fields = (role, kind, addr, atom[2], scopes[atom[3]], o.dest, val)
                role_events.append(
                    CompareEvent(*fields, expected_value)
                    if kind == "cas"
                    else Event(*fields)
                )
                continue
            mem = re.fullmatch(
                r"(ld|st)\.(relaxed|acquire|release)\.(cta|gpu|sys)(?:\.global)?\.b32",
                op,
            )
            load = re.fullmatch(r"(%r\d+),\[(%rd\d+)\]", operands)
            if not mem:
                raise Unsupported("unsupported instruction: " + instruction)
            if s.shared and (".global." in op or mem[3] != "cta"):
                raise MappingError("shared scope or space")
            kind = "load" if mem[1] == "ld" else "store"
            if kind == "load" and load and mem[2] != "release":
                p = load[2]
                v = None
            elif (
                kind == "store"
                and store
                and not store[2]
                and (store[3] in constants or store[3] in loads)
                and mem[2] != "acquire"
            ):
                p = store[1]
                v = constants.get(store[3], loads.get(store[3]))
            else:
                raise MappingError("unknown operand or illegal order")
            idx = pointers.get(p, len(s.memory))
            if idx >= len(s.memory):
                raise MappingError("unresolved address")
            address = list(s.memory)[idx]
            mapped = [e for e in role_events if e.kind != "fence"]
            expected = [o for o in t.operations if o.address]
            if len(mapped) >= len(expected):
                raise MappingError("extra memory event")
            o = expected[len(mapped)]
            if (o.op, o.address, o.value) != (kind, address, v):
                raise MappingError("operation or address mismatch")
            if load:
                shared_base.discard(load[1])
                constants.pop(load[1], None)
                loads[load[1]] = o.dest
            role_events.append(
                Event(role, kind, address, mem[2], scopes[mem[3]], o.dest, v)
            )
        if outputs != {o.dest for o in t.operations if o.dest} or sum(
            e.kind != "fence" for e in role_events
        ) != sum(bool(o.address) for o in t.operations):
            raise MappingError("incomplete operation mapping")
        if not all(compatible(s, e) for e in role_events):
            raise Unsupported("scope excludes participants")
        result.extend(role_events)
    if text:
        raise Unsupported("unparsed module suffix")
    return result
