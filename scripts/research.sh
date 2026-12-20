#!/usr/bin/env bash
set -euo pipefail
case "${1:-cpu}" in
  cpu|compiler|gpu|full)
    python -m gmml research evaluate --stage "${1:-cpu}"
    python -m gmml research report
    ;;
  replay)
    python -m gmml artifact validate research/evidence/MP_ar/bundle.json
    python -m gmml artifact validate research/evidence/lose-release/bundle.json
    python -m gmml research report --path research/results.json
    ;;
  *) echo 'Use cpu, compiler, gpu, full or replay' >&2; exit 2 ;;
esac
