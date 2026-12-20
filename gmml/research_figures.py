"""Static charts from a completed evaluation JSON, using trial-level summaries."""

from pathlib import Path
from statistics import mean


def figures(study: dict, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out.mkdir(parents=True, exist_ok=True)

    def finish(fig, name):
        for ext in ("svg", "pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=180)
        plt.close(fig)

    if "cpu" in study:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        runs = study["cpu"]["comparisons"]
        for strategy in sorted({r["strategy"] for r in runs}):
            growth = [r["growth"] for r in runs if r["strategy"] == strategy]
            ax.plot(
                range(1, len(growth[0]) + 1),
                [mean(col) for col in zip(*growth)],
                label=strategy,
            )
        ax.set(xlabel="Proposal budget", ylabel="Mean distinct modeled features")
        ax.legend(frameon=False, fontsize=8)
        rows = study["cpu"]["solver"]
        for i, row in enumerate(rows):
            bx.scatter(
                [i] * len(row["seconds"]),
                [1000 * v for v in row["seconds"]],
                color="#087b78",
            )
        bx.set_xticks(
            range(len(rows)), [r["name"] for r in rows], rotation=35, ha="right"
        )
        bx.set_ylabel("Source enumeration (ms)")
        finish(fig, "coverage")
    if "gpu" in study:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
        for policy, color in (("fixed", "#234b80"), ("adaptive", "#c35429")):
            for i, trial in enumerate(study["gpu"]):
                d = trial["summary"][policy]
                ax.plot(
                    range(1, len(d["growth"]) + 1),
                    d["growth"],
                    alpha=0.7,
                    color=color,
                    label=policy if i == 0 else None,
                )
                bx.scatter(
                    str(trial["seed"]),
                    d["throughput"] / 1e6,
                    color=color,
                    marker="o" if policy == "fixed" else "x",
                )
        ax.set(xlabel="Completed trials", ylabel="Distinct SB tuples", ylim=(0, 4.2))
        ax.legend(frameon=False)
        bx.set(xlabel="Campaign seed", ylabel="Million instances per second")
        finish(fig, "hardware")
    if "mutations" in study:
        fig, ax = plt.subplots(figsize=(6, 2.2), layout="constrained")
        values = study["mutations"]["counts"]
        ax.barh(list(values), list(values.values()), color="#116c70")
        ax.set_xlabel("Synthetic PTX transformations")
        finish(fig, "mutations")
