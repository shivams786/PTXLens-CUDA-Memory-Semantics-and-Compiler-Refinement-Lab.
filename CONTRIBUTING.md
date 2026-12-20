# Contributing

Add an example through scripts/catalog.py and regenerate the YAML with python scripts/catalog.py. Validate it, review each backend and document the predicate. Only update rules.json with python scripts/freeze.py after auditing the affected logic in oracle.py. Changes to a name alone cannot justify a classification.

Run the host suite, Ruff and the strict documentation build. For device changes include GPU and toolkit versions, test commands and raw histograms where available. Identify tests you could not run. Use public sources and independent examples.



Follow the [clean checkout procedure](docs/reproduction.md). Verify both a core wheel install and the unpacked source distribution before a release. Never commit generated profiles or raw result directories. The workflow uses read-only repository access. Keep untrusted pull requests off GPU hosts with access to local data.
