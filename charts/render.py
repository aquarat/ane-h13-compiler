"""Render the H13 measurement figures from the CSVs beside this file."""

import argparse
import csv
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
LEVELS = ("Boot", "Level 5")
SHAPES = ("o", "s")


def data(name, model):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return [row for row in csv.DictReader(f) if row["model"] == model]


def style(dark):
    bg, fg, muted = ("#101820", "#f1f5f9", "#b7c6d5") if dark else (
        "#ffffff", "#172633", "#475968")
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
        "svg.hashsalt": "ane-h13-measurements", "axes.axisbelow": True,
        "figure.facecolor": bg, "axes.facecolor": bg, "text.color": fg,
        "xtick.color": muted, "ytick.color": fg, "axes.labelcolor": muted,
        "axes.edgecolor": muted, "axes.spines.top": False,
        "axes.spines.left": False, "axes.spines.right": False,
        "grid.color": muted, "grid.alpha": 0.22, "legend.frameon": False,
    })
    return ("#69c7ff", "#ffbb74") if dark else ("#126d9b", "#aa4d00")


def panel(fig, ax, labels, title, note):
    fig.text(0.04, 0.96, title, fontsize=17, weight="bold", va="top")
    fig.text(0.04, 0.89, note, fontsize=10, va="top")
    for axis in ax:
        axis.set_yticks(range(len(labels)), labels)
        axis.set_ylim(len(labels) - 0.45, -0.65)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x")


def legend(fig, names, colors):
    handles = [Line2D([], [], marker=shape, color=color, linestyle="none", label=name)
               for name, color, shape in zip(names, colors, SHAPES)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.005),
               ncol=2, handletextpad=0.25)


def display_range(lo, hi):
    return f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"


def latency(model, colors):
    rows = data("latency", model)
    ref, = [row for row in rows if row["program"] == "Core ML"]
    lo, hi = float(ref["call_ms_low"]), float(ref["call_ms_high"])
    rows = [row for row in rows if row["program"] != "Core ML"]
    names = list(dict.fromkeys(row["program"] for row in rows))
    fig, ax = plt.subplots(figsize=(9, 2.8 + 0.52 * len(names)))
    fig.subplots_adjust(left=0.17, right=0.95, bottom=0.18, top=0.79)
    panel(fig, [ax], names, f"{model} latency per call",
          f"Core ML: {display_range(lo, hi)} ms (dashed reference).  Linux: warm call p50, including CPU work.")
    refcolor = mpl.rcParams["xtick.color"]
    ax.axvline(lo, linestyle="--", color=refcolor, lw=1)
    if hi != lo:
        ax.axvspan(lo, hi, color=refcolor, alpha=0.10)
        ax.axvline(hi, linestyle="--", color=refcolor, lw=1)
    xmax = max(float(row["call_ms_high"]) for row in rows)
    for row in rows:
        y = names.index(row["program"])
        color, marker = refcolor, "D"
        if row["level"]:
            k = LEVELS.index(row["level"])
            y += (k - 0.5) * 0.38
            color, marker = colors[k], SHAPES[k]
        lo, hi = float(row["call_ms_low"]), float(row["call_ms_high"])
        ax.plot([lo, hi], [y, y], color=color, marker=marker, ms=5)
        ax.annotate(display_range(lo, hi), (hi, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set(xlim=(0, xmax * 1.23), xlabel="Elapsed time per call (ms)")
    legend(fig, LEVELS, colors)
    return fig


def energy(model, colors):
    groups = defaultdict(list)
    for row in data("energy", model):
        name = row["backend"]
        if name == "ANE":
            name = f"{row['program']} · {row['level']}"
        groups[name].append(row)
    fig, ax = plt.subplots(figsize=(10, 3.3 + 0.48 * len(groups)))
    fig.subplots_adjust(left=0.18, right=0.70, bottom=0.23, top=0.74)
    panel(fig, [ax], list(groups), f"{model} energy per call",
          "Whole-system energy. Table ranges span reported values; Core ML values are approximate.")
    for k, (metric, x) in enumerate([("Above idle", 1.04), ("Gross", 1.36)]):
        ax.text(x, 1.03, metric, transform=ax.transAxes, color=colors[k], weight="bold")
    for y, (name, runs) in enumerate(groups.items()):
        intervals = [
            (min(float(r["above_idle_mJ_low"]) for r in runs),
             max(float(r["above_idle_mJ_high"]) for r in runs)),
            (min(float(r["gross_mJ"]) for r in runs), max(float(r["gross_mJ"]) for r in runs)),
        ]
        ax.plot([intervals[0][0], intervals[1][1]], [y, y], color=mpl.rcParams["grid.color"], lw=1)
        for k, (lo, hi) in enumerate(intervals):
            ax.plot([lo, hi], [y, y], color=colors[k], marker=SHAPES[k], ms=5)
            text = ("≈" if name == "Core ML" else "") + display_range(lo, hi)
            ax.text((1.04, 1.36)[k], y, text, transform=ax.get_yaxis_transform(), va="center")
    ticks = (20, 50, 100, 200, 500, 1000, 2500)
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
    ax.set(xlim=(17, 2800), xlabel="Energy per call (mJ, logarithmic scale)")
    legend(fig, ("Above idle", "Gross"), colors)
    return fig


def stages(model, colors):
    rows = data("stages", model)
    labels = list(dict.fromkeys(row["stage"] for row in rows))
    programs = list(dict.fromkeys(row["program"] for row in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0 + 0.42 * len(labels)), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.2, top=0.72, wspace=0.12)
    scope = "ANE trunk only" if model == "Recognizer" else "ANE program 1 only"
    panel(fig, axes, labels, f"{model} device time by stage",
          f"{scope}. Each bar sums per-task median times; both panels use the same scale.")
    for ax, key, level in zip(axes, ("boot_ms", "level5_ms"), LEVELS):
        ax.set_title(level, loc="left", weight="bold")
        ax.set_xlabel("Device time (ms)")
        for k, program in enumerate(programs):
            items = [row for row in rows if row["program"] == program]
            ax.barh([labels.index(row["stage"]) + (k - 0.5) * 0.34 for row in items],
                    [float(row[key]) for row in items], height=0.32,
                    color=colors[k], label=program, hatch=("", "//")[k])
    axes[0].set_xlim(left=0)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", bbox_to_anchor=(0.03, 0.005), ncol=2)
    return fig


def work(model, colors):
    groups = defaultdict(list)
    for row in data("work", model):
        groups[row["program"]].append(row)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3 + 0.45 * len(groups)), sharey=True)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.17, top=0.72, wspace=0.20)
    scope = ("ANE work; projection moves to CPU after baseline." if model == "Recognizer"
             else "ANE programs 1 + 2.")
    panel(fig, axes, list(groups), f"{model} tasks and multiply-accumulates",
          f"{scope} Same counts at both levels. Sparse MACs are dense-equivalent.")
    for k, (ax, metric, title) in enumerate(zip(axes, ("tasks", "geometry_gmac"),
                                               ("Tasks per call", "GMAC per call"))):
        values = [sum(float(row[metric]) for row in rows) for rows in groups.values()]
        bars = ax.barh(range(len(values)), values, height=0.57, color=colors[k])
        ax.bar_label(bars, labels=[f"{v:,.0f}" if k == 0 else f"{v:.2f}" for v in values],
                     padding=4, fontsize=9)
        ax.set(xlim=(0, max(values) * 1.24), xlabel=title)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    return fig


def coefficients(model, colors):
    rows = data("coefficients", model)
    labels = [f"{row['program']} · {row['change']}" for row in rows]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.35, right=0.97, bottom=0.22, top=0.76)
    panel(fig, [ax], labels, "Recognizer device time with compressed weights",
          "Whole ANE trunk, measured after each change. The final row is from a separate run.")
    for k, key in enumerate(("boot_ms", "level5_ms")):
        values = [float(row[key]) for row in rows]
        bars = ax.barh([y + (k - 0.5) * 0.35 for y in range(len(rows))],
                       values, height=0.31, color=colors[k], label=LEVELS[k], hatch=("", "//")[k])
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set(xlim=(0, 12), xlabel="Device time (ms)")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", bbox_to_anchor=(0.03, 0.005), ncol=2)
    return fig


def comparison(model, colors):
    rows = data("comparison", model)
    names = [r["backend"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    fig.subplots_adjust(left=0.25, right=0.96, top=0.73, bottom=0.16, wspace=0.14)
    panel(fig, axes, names, model, rows[0]["scope"])
    for axis, key, label, color in zip(axes, ["latency_ms", "above_idle_mj"],
                                      ["Warm median (ms)", "Above idle (mJ/call)"], colors):
        values = [float(r[key]) for r in rows]
        bars = axis.barh(range(len(rows)), values, height=0.55, color=color)
        axis.bar_label(bars, labels=[f"{v:g}" for v in values], padding=4)
        axis.set(xlabel=label, xlim=(0, max(values)*1.34))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare rendered bytes with existing SVGs")
    args = parser.parse_args()
    changed = []
    count = 0
    for dark in (False, True):
        colors = style(dark)
        for model, plots in {"Recognizer": [latency, energy, stages, work, coefficients],
                             "Detector": [latency, energy, stages, work],
                             "Antelopev2": [comparison], "J314s": [comparison],
                             "CLIP": [comparison], "J314s-CLIP": [comparison],
                             "J314s-Antelopev2": [comparison]}.items():
            for render in plots:
                count += 1
                fig = render(model, colors)
                name = f"{model.lower()}-{render.__name__}{'-dark' if dark else ''}.svg"
                path = ROOT / name
                image = BytesIO()
                fig.savefig(image, format="svg", metadata={"Date": None, "Title": fig.texts[0].get_text()})
                plt.close(fig)
                if args.check:
                    if not path.exists() or path.read_bytes() != image.getvalue():
                        changed.append(name)
                else:
                    path.write_bytes(image.getvalue())
    if changed:
        raise SystemExit("SVG differs: " + ", ".join(changed))
    print(f"{'Verified' if args.check else 'Rendered'} {count} SVGs.")


if __name__ == "__main__":
    main()
