#!/usr/bin/env bash
# Run from the repository root. Avoid installing into the system interpreter.
set -euo pipefail
envdir="${GMML_ENV:-$HOME/.venvs/gmml}"
test -f pyproject.toml && test -f gmml/spec.py || { echo "Run from the lab root" >&2; exit 1; }
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else "Python 3.11+ required")'
if [[ ! -f "$envdir/pyvenv.cfg" ]]; then
  python3 -m venv --without-pip "$envdir"
fi
py="$envdir/bin/python"
"$py" -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info >= (3, 11)'
if ! "$py" -m pip --version >/dev/null 2>&1; then
  if ! "$py" -m ensurepip --upgrade --default-pip; then
    # Some distributions ship pip separately from ensurepip.
    python3 -m pip --python "$py" install pip
  fi
fi
pins=()
if "$py" -c 'import sys, platform; sys.exit(sys.version_info[:2] != (3, 12) or sys.platform != "linux" or platform.machine() != "x86_64")'; then
  pins=(-c constraints-py312-linux.txt)
fi
"$py" -m pip install "${pins[@]}" -e '.[analysis,dashboard,dev,release,research]'
"$py" -m pip check
printf 'Run source "%s/bin/activate"\n' "$envdir"
