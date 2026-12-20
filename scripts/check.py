import subprocess

from gmml.compiler import compile_specs
from gmml.spec import catalog, read

for b in ["cuda", "ptx"]:
    specs = []
    for name in catalog():
        s = read(name)
        try:
            s.supports(b)
        except ValueError:
            continue
        specs.append(s)
    path = compile_specs(specs, b, inspect="all")
    print(b, len(specs), path, flush=True)
    print(
        subprocess.check_output(
            [path / "lab", "0", "1024", "512", "128", "42", "0", "32"], text=True
        )
    )
