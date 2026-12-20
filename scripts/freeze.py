"""Only run after reviewing the catalog against oracle.py."""

import json

from gmml.spec import ROOT, catalog, read

(ROOT / "rules.json").write_text(
    json.dumps({k: read(k).digest for k in catalog()}, indent=2) + "\n"
)
