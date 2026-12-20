import csv
import json
import math
from pathlib import Path

from .spec import Spec


def records(path, *, historical=False):
    paths = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    if not paths:
        raise ValueError("no experiment records")
    for p in paths:
        d = json.loads(p.read_text())
        spec = Spec.model_validate(d["spec"])
        spec.supports(d["backend"])
        from .oracle import target
        from .runner import key

        if (
            d["target"] != key(target(spec))
            or d["name"] != spec.name
            or d["valid"] <= 0
            or any(type(v) != int or v <= 0 for v in d["counts"].values())
            or d["status"] != "complete"
            or d["incomplete"]
            or d["invalid"]
            or d["valid"] != d["requested"]
            or sum(d["counts"].values()) != d["valid"]
            or spec.digest != d["sha256"]
        ):
            raise ValueError(f"invalid record {p}")
        from collections import Counter

        counts = Counter()
        for trial in d["trials"]:
            if (
                trial["invalid"]
                or trial["valid"] <= 0
                or min(trial["same_sm"], trial["different_sm"]) < 0
                or any(type(v) != int or v <= 0 for v in trial["counts"].values())
                or sum(trial["counts"].values()) != trial["valid"]
                or trial["same_sm"] + trial["different_sm"] != trial["valid"]
            ):
                raise ValueError("trial mismatch")
            counts.update(trial["counts"])
        if dict(counts) != d["counts"]:
            raise ValueError("trial totals mismatch")
        validate_summary(p, d, spec)
        if not historical:
            from .oracle import classify

            for judgment in d["oracle"].values():
                current = classify(spec, d["backend"], judgment["outcome"])
                if current["classification"] != judgment["classification"]:
                    raise ValueError(
                        f"stale or inconsistent classification in {p}. Run gmml regression to compare rules."
                    )
        yield d


def validate_summary(path, d, spec):
    """Verify derived fields against the raw trials without rewriting historical labels."""
    expected = set(d["counts"]) | {d["target"]}
    if set(d["oracle"]) != expected:
        raise ValueError(f"missing or unexpected oracle entries in {path}")
    for k, j in d["oracle"].items():
        values = j["outcome"]
        if (
            len(values) != len(spec.regs)
            or any(type(v) != int or not -(2**31) <= v < 2**31 for v in values)
            or k != ",".join(map(str, values))
        ):
            raise ValueError(f"invalid outcome in {path}")
    alerts = {
        k
        for k in d["counts"]
        if d["oracle"][k]["classification"]
        in ("forbidden", "outside model assumptions")
    }
    seconds = sum(t["seconds"] for t in d["trials"])
    if (
        any(not math.isfinite(t["seconds"]) or t["seconds"] <= 0 for t in d["trials"])
        or d["seconds"] != seconds
        or not math.isclose(d["throughput"], d["valid"] / seconds)
        or d["frequency"] != {k: v / d["valid"] for k, v in d["counts"].items()}
        or set(d["alerts"]) != alerts
    ):
        raise ValueError(f"inconsistent record summary in {path}")
    mode = d.get("aggregation", "host")
    if mode not in ("gpu", "host", "verify"):
        raise ValueError("unknown aggregation")
    for i, t in enumerate(d["trials"]):
        expected_command = [
            str(Path(d["build"]) / "lab"),
            *map(
                str,
                (
                    d["index"],
                    t["valid"],
                    min(d["batch"], t["valid"]),
                    d["block"],
                    (d["seed"] + i) % 2**32,
                    d["delay"],
                    d["memory_mib"],
                ),
            ),
        ]
        if mode != "host":
            expected_command.append(mode)
        if t["command"] != expected_command:
            raise ValueError("trial command disagrees with configuration")
        batches = (t["valid"] + d["batch"] - 1) // d["batch"] if mode != "host" else 0
        reduced, fallback = t.get("reduced_batches", 0), t.get("fallback_batches", 0)
        if min(reduced, fallback) < 0 or reduced + fallback != batches:
            raise ValueError("incorrect collector accounting")
    sidecar = path.with_suffix(".csv")
    if sidecar.exists():
        with sidecar.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(expected) or {r["outcome"] for r in rows} != expected:
            raise ValueError(f"CSV outcomes disagree in {sidecar}")
        for row in rows:
            k = row["outcome"]
            if (
                int(row["count"]) != d["counts"].get(k, 0)
                or float(row["frequency"]) != d["frequency"].get(k, 0)
                or row["classification"] != d["oracle"][k]["classification"]
            ):
                raise ValueError(f"CSV summary disagrees in {sidecar}")


def interval(k, n):
    from scipy.stats import binomtest

    test = binomtest(k, n)
    return {
        method: list(test.proportion_ci(method=method))
        for method in ("wilson", "exact")
    }


def harness(d):
    return d.get("layout", "compact") + (
        " uniform" if d.get("uniform") else " branched"
    )


def analyze(d):
    import numpy as np

    n = d["valid"]
    k = d["counts"].get(d["target"], 0)
    hits = np.array([t["counts"].get(d["target"], 0) for t in d["trials"]])
    ns = np.array([t["valid"] for t in d["trials"]])
    return {
        "name": d["name"],
        "backend": d["backend"],
        "harness": harness(d),
        "aggregation": d.get("aggregation", "host"),
        "placement": d["spec"]["experiment"]["placement"],
        "scopes": sorted(
            {o["scope"] for t in d["spec"]["threads"] for o in t["operations"]}
        ),
        "orders": sorted(
            {o["order"] for t in d["spec"]["threads"] for o in t["operations"]}
        ),
        "outcome_rates": {k: d["counts"].get(k, 0) / n for k in d["oracle"]},
        "collection_ms": sum(t["collection_ms"] for t in d["trials"])
        if all("collection_ms" in t for t in d["trials"])
        else None,
        "sha256": d["sha256"],
        "target": d["target"],
        "classification": d["oracle"][d["target"]]["classification"],
        "hits": k,
        "n": n,
        "rate": k / n,
        "trial_sd": float(np.std(hits / ns, ddof=1)) if len(ns) > 1 else None,
        "convergence": (hits.cumsum() / ns.cumsum()).tolist(),
        "iid_intervals": {o: interval(d["counts"].get(o, 0), n) for o in d["oracle"]},
        "iid_zero_upper": -math.expm1(math.log(0.05) / n) if not k else None,
        "throughput": d["throughput"],
        "alerts": d["alerts"],
        "assumptions": "95% binomial intervals are illustrative only. SIMT, batching and scheduling can correlate instances.",
    }


def report(path, out=Path("reports")):
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.express as px

    from .figures import comparisons, save

    data = list(records(path))
    rows = [analyze(d) for d in data]
    out.mkdir(exist_ok=True, parents=True)
    (out / "statistics.json").write_text(json.dumps(rows, indent=2))
    comparisons(data, rows, out)
    df = pd.DataFrame(rows)
    df["label"] = (
        df.name
        + " / "
        + df.backend
        + " / "
        + df.harness
        + " / "
        + df.aggregation
        + " / "
        + df.n.astype(str)
    )
    df.to_csv(out / "summary.csv", index=False)
    # Keep binary histograms visible even when the target never occurs.
    pairs = [
        d
        for d in data
        if len(d["spec"]["outcome_of_interest"]) == 2
        and set(d["counts"]) <= {"0,0", "0,1", "1,0", "1,1"}
        and (len(d["counts"]) > 1 or d["name"].startswith(("SB_", "MP_")))
    ]
    if pairs:
        fig, ax = plt.subplots(figsize=(10, max(4, len(pairs) * 0.31 + 1.6)))
        left = [0.0] * len(pairs)
        for k, color in zip(
            ["0,0", "0,1", "1,0", "1,1"], ["#274060", "#449c94", "#e7ad4e", "#b85448"]
        ):
            values = [d["counts"].get(k, 0) / d["valid"] for d in pairs]
            ax.barh(range(len(pairs)), values, left=left, color=color, label=k)
            left = [a + b for a, b in zip(left, values)]
        ax.set_yticks(
            range(len(pairs)),
            [
                f"{d['name']}  {d['backend']} {harness(d)}  {d['valid']:,}"
                for d in pairs
            ],
            fontsize=8,
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title("Observed register pairs", loc="left", pad=14)
        ax.set_xlabel("Fraction of valid instances")
        ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
        fig.tight_layout()
        save(fig, out, "pairs")
    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.26)))
    ax.barh(
        range(len(df)),
        df.rate,
        color=["#136f79" if b == "cuda" else "#cd6829" for b in df.backend],
    )
    ax.set_yticks(range(len(df)), df.label, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Observed fraction of target outcomes")
    ax.set_title("Target frequencies by configuration and backend")
    fig.tight_layout()
    save(fig, out, "rates")
    px.scatter(
        df,
        x="throughput",
        y="rate",
        color="backend",
        hover_name="label",
        hover_data=["hits", "target", "classification"],
        labels={"throughput": "Valid instances / second", "rate": "Target fraction"},
    ).write_html(out / "interactive.html")
    lines = [
        "# GPU Memory Model Lab",
        "",
        f"{len(rows)} records, {int(df.n.sum()):,} valid instances. {sum(bool(r['alerts']) for r in rows)} records with oracle alerts.",
        "",
        rows[0]["assumptions"],
        "",
        "Absence does not establish impossibility. Throughput includes reset, transfers, launch, synchronization and host aggregation.",
        "",
        "![Target rates and convergence](rare-convergence.png)",
        "",
        "![Backend and configuration comparisons](comparisons.png)",
        "",
        "![Stored decisions and observations](decisions.png)",
        "",
        "![Selected binary outcomes](pairs.png)" if pairs else "",
        "",
        "![Target frequencies](rates.png)",
        "",
        "|Configuration|Target|Hits|Classification|Instances/s|",
        "|---|---|---:|---|---:|",
    ]
    for r in rows:
        lines.append(
            f"|{r['name']} {r['backend']} {r['harness']} {r['aggregation']}|{r['target']}|{r['hits']}/{r['n']}|{r['classification']}|{r['throughput']:.0f}|"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return out / "report.md"
