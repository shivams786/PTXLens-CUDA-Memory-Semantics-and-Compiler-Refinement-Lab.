"""Run with an isolated Python interpreter after installing the built wheel."""

import json
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

from gmml.compiler import generate
from gmml.pairs import CASES, translate
from gmml.spec import ROOT, catalog, read


def main():
    package = distribution("gpu-memory-model-lab")
    if not ROOT.resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"imported outside the test environment: {ROOT}")
    if package.metadata["License-Expression"] != "MIT" or not package.read_text(
        "METADATA"
    ):
        raise RuntimeError("missing package metadata")
    if not any(str(p).endswith(".dist-info/licenses/LICENSE") for p in package.files):
        raise RuntimeError("missing license")
    if set(catalog()) != CASES or len(CASES) != 51:
        raise RuntimeError("incomplete installed catalog")
    for name in CASES:
        spec = read(name)
        if not translate(spec).startswith(f"C {name}\n"):
            raise RuntimeError(f"unexpected litmus translation for {name}")
        if f"kernel_{name}" not in generate([spec], "ptx"):
            raise RuntimeError(f"missing generated kernel for {name}")
    if not (ROOT / "ptx-pairs.cat").is_file():
        raise RuntimeError("missing CAT file")
    cli = Path(sys.executable).parent / "gmml"
    names = subprocess.check_output([cli, "list-tests"], text=True).splitlines()
    if sorted(names) != sorted(CASES):
        raise RuntimeError("incorrect console entry point")
    desc = subprocess.check_output(
        [sys.executable, "-I", "-m", "gmml", "describe", "MP_ar"], text=True
    )
    if json.loads(desc)["sha256"] != read("MP_ar").digest:
        raise RuntimeError("module entry point mismatch")
    print(
        f"Installed {package.version}: {len(names)} inputs, CUDA template, rules, CAT and both entry points checked"
    )


if __name__ == "__main__":
    main()
