"""Build a private-path screened source archive from committed files only."""

import hashlib
import io
import re
import subprocess
import zipfile
from pathlib import Path


def pack():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    raw = subprocess.check_output(["git", "archive", "--format=zip", revision])
    archive = Path("build") / f"gmml-{revision[:10]}.zip"
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = set(z.namelist())
        required = {
            "research/results.json",
            "paper/main.tex",
            "scripts/research.sh",
            "research/evidence/MP_ar/bundle.json",
            "gmml/semantics.py",
        }
        if not required <= names:
            raise ValueError(f"missing {required - names}")
        for name in names:
            if name.endswith(".pdf"):
                continue
            data = z.read(name)
            if re.search(
                rb"(?i)/(?:home|mnt/[a-z]|Users)/|GPU-[a-f0-9]{8}-|ghp_[a-z0-9]{30}|BEGIN [A-Z ]*PRIVATE KEY",
                data,
            ):
                raise ValueError(f"review {name} for private data")
    archive.write_bytes(raw)
    print(archive, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    pack()
