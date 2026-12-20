"""Descriptive panels. Observations and model decisions stay separate."""

from textwrap import fill


def save(fig, out, name):
    from matplotlib import pyplot as plt

    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def comparisons(data, rows, out):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    colors = {"cuda": "#165c76", "ptx": "#b45129"}
    frame = pd.DataFrame(rows)
    frame["family"] = frame.name.str.split("_").str[0]
    frame["scope"] = frame.scopes.map(" + ".join)
    frame["order"] = frame.orders.map(" + ".join)
    frame["id"] = np.arange(1, len(frame) + 1)
    frame["logged"] = frame.rate.where(frame.hits > 0, frame.iid_zero_upper)
    fig, (ax, conv) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for backend, color in colors.items():
        part = frame[frame.backend == backend]
        for present, marker in ((True, "o"), (False, "v")):
            group = part[(part.hits > 0) == present]
            if not group.empty:
                ax.scatter(
                    group.id,
                    group.logged,
                    marker=marker,
                    color=color,
                    s=23,
                    label=f"{backend.upper()} "
                    + ("observed" if present else "zero-hit bound"),
                )
    ax.set_yscale("log")
    ax.set(
        title="Target rates and zero-hit limits",
        xlabel="Record number in summary.csv",
        ylabel="Fraction (log scale)",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    partial = frame[(frame.hits > 0) & (frame.hits < frame.n)]
    featured = (
        (partial if not partial.empty else frame)
        .sort_values(["hits", "n"], ascending=False)
        .iloc[0]
    )
    series = featured.convergence
    conv.plot(
        range(1, len(series) + 1), series, marker="o", color=colors[featured.backend]
    )
    conv.set(
        title=f"Record {featured.id}  ·  {featured['name']}  ·  {featured.backend.upper()}",
        xlabel="Completed trials",
        ylabel="Cumulative target fraction",
        ylim=(0, None),
    )
    conv.set_xticks(range(1, len(series) + 1, max(1, len(series) // 8)))
    conv.grid(axis="y", alpha=0.2)
    fig.supxlabel(
        "Triangles show illustrative one-sided 95% binomial bounds. Trials and instances may be correlated.",
        fontsize=9,
    )
    save(fig, out, "rare-convergence")

    # Medians give each record equal weight. Never treat missing combinations as zero.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, column, title in zip(
        axes.flat,
        ("family", "placement", "scope", "order"),
        ("Family", "Role placement", "Scopes used", "Orders used"),
    ):
        table = (
            frame.pivot_table(
                index=column, columns="backend", values="throughput", aggfunc="median"
            )
            / 1e6
        )
        if column == "order":
            image = ax.imshow(table, cmap="Blues", aspect="auto", vmin=0)
            ax.set_xticks(range(len(table.columns)), table.columns.str.upper())
            ax.set_yticks(
                range(len(table.index)), [fill(v, 27) for v in table.index], fontsize=8
            )
            for i, values in enumerate(table.to_numpy()):
                for j, v in enumerate(values):
                    ax.text(
                        j,
                        i,
                        "—" if np.isnan(v) else f"{v:.2f}",
                        ha="center",
                        va="center",
                        color="white" if image.norm(v) > 0.6 else "#123040",
                    )
        else:
            for i, backend in enumerate(table.columns):
                y = np.arange(len(table)) + (i - (len(table.columns) - 1) / 2) * 0.32
                ax.barh(
                    y,
                    table[backend],
                    height=0.3,
                    color=colors[backend],
                    label=backend.upper(),
                )
            ax.set_yticks(range(len(table)), table.index, fontsize=8)
            ax.legend(fontsize=8)
            ax.grid(axis="x", alpha=0.16)
        ax.set_title(title, loc="left")
    fig.suptitle(
        "Median throughput by backend  ·  million valid instances per second",
        fontsize=15,
    )
    fig.supxlabel(
        "Each record has equal weight. Groups mix workloads and launch settings. Blank cells have no data.",
        fontsize=9,
    )
    save(fig, out, "comparisons")

    # The stored oracle covers observed outcomes and the target, not the entire domain.
    matrix = {}
    for d in data:
        for outcome, decision in d["oracle"].items():
            label = decision["classification"]
            counts = matrix.setdefault(label, [0, 0])
            counts[int(outcome in d["counts"])] += 1
    decisions = pd.DataFrame.from_dict(
        matrix, orient="index", columns=["Unseen target", "Observed tuple"]
    )
    decisions.to_csv(out / "decisions.csv", index_label="stored_classification")
    fig, ax = plt.subplots(figsize=(7, 2 + len(decisions) * 0.6), layout="constrained")
    image = ax.imshow(decisions, cmap="GnBu", aspect="auto", vmin=0)
    ax.set_xticks([0, 1], decisions.columns)
    ax.set_yticks(range(len(decisions)), decisions.index)
    for i, values in enumerate(decisions.to_numpy()):
        for j, v in enumerate(values):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if image.norm(v) > 0.65 else "#123040",
            )
    ax.set_title("Stored oracle decisions and observations", pad=13)
    ax.set_xlabel("Counts of record/tuple pairs, including each designated target")
    save(fig, out, "decisions")
