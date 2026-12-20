# Methodology manuscript

Run from the repository root after installing the research environment.

```bash
python -m gmml research report --path research/results.json --out paper/figures
tectonic paper/main.tex
```

Tectonic may download its standard TeX bundle on the first run. The checked-in plot PDFs are generated from research/results.json. The bibliography records sources for the comparison matrix. Regenerate the table and narrative if rerunning with different measurements. This is a preliminary evaluation on one GPU. No synchronization-breaking compiler optimization has been confirmed.
