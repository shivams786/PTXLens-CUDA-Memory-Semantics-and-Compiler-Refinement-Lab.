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
from .semantics import CompareEvent, Event, Unsupported, compatible, source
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
    for t in s.threads:
        lines.append(f'extern "C" __global__ void role{t.id}({args})' + "{")
        lines.extend(emit(s, o, "cuda") for o in t.operations)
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
    version = subprocess.check_output(
        [tool, "--version"], text=True, timeout=10
    ).strip()
    common = [compiler, "-std=c++20", f"-O{opt}"]
    if compiler == "nvcc":
        common.extend([f"-arch=sm_{arch}", f"-Xptxas=-O{opt}", "-ptx"])
    else:
        common.extend(["--cuda-device-only", f"--cuda-gpu-arch=sm_{arch}", "-S"])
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
                cmd,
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


def parse_ptx(s: Spec, text: str) -> list[Event]:
    """Accept whole straight-line role modules. No implicit skip of statements."""
    source(s)
    text = re.sub(r"//[^\n]*", "", text).strip()
    header = re.match(
        r"\.version\s+9\.3\s+\.target\s+sm_\d+\s+\.address_size\s+64\s+", text
    )
    if not header:
        raise Unsupported("requires PTX ISA 9.3, SM target, 64-bit addresses")
    text = text[header.end() :].strip()
    result = []
    for role, t in enumerate(s.threads):
        match = re.match(
            rf"\.visible\s+\.entry\s+role{role}\s*\(([^()]*)\)\s*\{{([^{{}}]*)\}}", text
        )
        if not match:
            raise MappingError("missing or complex role entry")
        args, body = match.groups()
        text = text[match.end() :].strip()
        params = [f"role{role}_param_{i}" for i in range(len(s.memory) + 1)]
        if re.sub(r"\s", "", args) != ",".join(".param.u64" + p for p in params):
            raise MappingError("parameter layout")
        statements = [x.strip() for x in body.split(";")]
        if statements[-2:] != ["ret", ""]:
            raise Unsupported("unexpected control flow or missing return")
        pointers = {}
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
            if op == "ld.param.u64" and ptr and ptr[2] in params:
                pointers[ptr[1]] = params.index(ptr[2])
                continue
            cvt = re.fullmatch(r"(%rd\d+),(%rd\d+)", operands)
            if op == "cvta.to.global.u64" and cvt and cvt[2] in pointers:
                pointers[cvt[1]] = pointers[cvt[2]]
                continue
            literal = re.fullmatch(r"(%r\d+),(-?\d+)", operands)
            if op == "mov.u32" and literal:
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
            if op == "st.global.u32" and store:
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
                o = expected[mapped]
                if (o.op, o.address, o.value, o.expected) != (
                    kind,
                    addr,
                    val,
                    expected_value,
                ):
                    raise MappingError("atomic operand mismatch")
                constants.pop(arguments[1], None)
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
            kind = "load" if mem[1] == "ld" else "store"
            if kind == "load" and load and mem[2] != "release":
                p = load[2]
                v = None
            elif (
                kind == "store"
                and store
                and not store[2]
                and store[3] in constants
                and mem[2] != "acquire"
            ):
                p = store[1]
                v = constants[store[3]]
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
