"""Figures for the manuscript.

Print and greyscale safe by construction: every series is identified by a dash
pattern, a marker shape and a direct label at the end of its line, so nothing
depends on colour being reproduced. No legend box is used where direct labels
fit, and no series is distinguished by colour alone.

Every value plotted is a mean over the 30 analysed datasets of that dataset's
own cell means, which is the unit of analysis used in every test in the paper.
Nothing is smoothed, interpolated or simulated.

Writes figures/fig1_rule.pdf and figures/fig2_mechanism.pdf.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_e3 import guard, calibrate, TOL  # noqa: E402
from datafiles import e3

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figures"
EXCLUDE = {"parkinsons", "sonar"}

INK, MID, LIGHT = "#1a1a1a", "#6e6e6e", "#a8a8a8"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MID,
    "axes.linewidth": 0.7,
    "xtick.color": MID,
    "ytick.color": MID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
})


def ranked(path: Path) -> pd.DataFrame:
    """Load a panel and add the within-dataset rank of the training size.

    Training grids are geometric and dataset-specific, so raw n is not shared
    across datasets. The rank (1 = smallest of six) is, and the median n at
    each rank is used for the axis so the reader sees real sample sizes.
    """
    d = pd.read_csv(path)
    d = d[~d.dataset.isin(EXCLUDE)].copy()
    d["rank"] = d.groupby(["dataset", "rule"]).n_train.rank(method="dense").astype(int)
    return d


def curve(d: pd.DataFrame, rule: str, col: str = "ambiguity",
          min_size: int | None = None) -> np.ndarray:
    s = d[d.rule == rule]
    if min_size is not None:
        s = s[s.rashomon_size >= min_size]
    per = s.groupby(["dataset", "rank"])[col].mean().reset_index()
    return per.groupby("rank")[col].mean().reindex(range(1, 7)).to_numpy()


def style(ax, xs):
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(int(x)) for x in xs])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("training set size $n$ (median across datasets)")


def label_end(ax, xs, ys, text, dy=0.0, color=INK):
    ax.annotate(text, xy=(xs[-1], ys[-1]), xytext=(4, dy), textcoords="offset points",
                va="center", ha="left", fontsize=8, color=color)


SERIES = [
    ("top_3",    INK,   "-",  "o", "top-3"),
    ("eps_0.05", MID,   "--", "s", r"$\epsilon=0.05$"),
    ("eps_0.01", LIGHT, ":",  "^", r"$\epsilon=0.01$"),
]


def fig1(d: pd.DataFrame, xs: np.ndarray) -> None:
    """Three panels, one argument.

    Panels (a) and (c) plot ambiguity divided by its own value at the smallest
    n. The rules sit at very different absolute levels -- top-3 near 0.19,
    epsilon=0.01 near 0.055 -- so on a shared raw axis the epsilon curves are
    flattened against the bottom and the reversal, which is the point, cannot
    be seen. Indexing each rule to its own starting value puts direction on a
    common scale. The absolute value at the smallest n is printed next to each
    label so no information is lost, and a reference line marks "no change".
    """
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.25))

    def indexed(ax, min_size, title, offsets):
        ax.axhline(1.0, color="#c9c9c9", lw=0.9, ls=(0, (2, 2)), zorder=1)
        series = SERIES if min_size is None else SERIES[1:]
        for (rule, c, ls, mk, lab), dy in zip(series, offsets):
            y = curve(d, rule, min_size=min_size)
            ax.plot(xs, y / y[0], ls, color=c, marker=mk, ms=3.6, lw=1.4, zorder=3)
            label_end(ax, xs, y / y[0], f"{lab}\n({y[0]:.3f} at $n$=23)", dy=dy, color=c)
        ax.set_title(title, loc="left")
        style(ax, xs)
        ax.set_xlim(xs[0] * 0.92, xs[-1] * 2.4)

    ax = axes[0]
    indexed(ax, None, "(a) the rule decides the direction", [6, -8, 4])
    ax.set_ylabel("ambiguity, relative to its value at $n{=}23$")

    ax = axes[1]
    for rule, c, ls, mk, lab in SERIES[1:]:
        s = d[d.rule == rule].assign(sg=lambda f: (f.rashomon_size <= 1).astype(float))
        y = (s.groupby(["dataset", "rank"]).sg.mean().reset_index()
              .groupby("rank").sg.mean().reindex(range(1, 7)).to_numpy())
        ax.plot(xs, y, ls, color=c, marker=mk, ms=3.6, lw=1.4, zorder=3)
        label_end(ax, xs, y, lab, color=c)
    ax.axhline(0, color=INK, lw=1.4, zorder=3)
    ax.annotate("top-3 (0 by construction)", xy=(xs[-1], 0), xytext=(4, 9),
                textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_ylabel("share of cells holding one model")
    ax.set_title("(b) and the set collapses, unevenly", loc="left")
    ax.set_ylim(-0.04, 0.56)
    style(ax, xs)
    ax.set_xlim(xs[0] * 0.92, xs[-1] * 2.8)

    ax = axes[2]
    indexed(ax, 2, "(c) remove the collapsed cells", [8, -8])
    ax.set_ylabel("same, cells with $\\geq 2$ models")

    lo = min(a.get_ylim()[0] for a in (axes[0], axes[2]))
    hi = max(a.get_ylim()[1] for a in (axes[0], axes[2]))
    axes[0].set_ylim(lo, hi)
    axes[2].set_ylim(lo, hi)

    fig.tight_layout()
    fig.savefig(FIGS / "fig1_rule.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2() -> None:
    e = pd.read_csv(e3("e3_mixed"))
    e = e[~e.dataset.isin(EXCLUDE)]
    e, _ = guard(e)
    lab = calibrate(e, "top_3", "label")
    fea = calibrate(e, "top_3", "feature")
    j = lab[lab.gap <= TOL].merge(fea[fea.gap <= TOL], on="dataset",
                                  suffixes=("_lab", "_fea"))

    conds = [("large,\nfeature noise", j.amb_l_fea, j.test_l_fea),
             ("small,\nclean", j.amb_s_lab, j.test_s_lab),
             ("large,\nlabel flips", j.amb_l_lab, j.test_l_lab)]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2),
                             gridspec_kw={"width_ratios": [1, 1.25]})

    ax = axes[0]
    xpos = np.arange(3)
    for i, (name, amb, acc) in enumerate(conds):
        ax.scatter(np.full(len(amb), i) + np.random.default_rng(0).normal(0, 0.055, len(amb)),
                   amb, s=9, facecolor="none", edgecolor=LIGHT, linewidth=0.7, zorder=2)
        ax.plot([i - 0.26, i + 0.26], [amb.mean()] * 2, color=INK, lw=2.0, zorder=4)
        ax.annotate(f"{amb.mean():.3f}", xy=(i + 0.27, amb.mean()), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=8.5, color=INK)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{nm}\ntest acc. {acc.mean():.3f}"
                        for nm, _, acc in conds], fontsize=7.6)
    ax.set_ylabel("ambiguity")
    ax.set_title(f"(a) three conditions, one accuracy  ($n={len(j)}$ datasets)", loc="left")
    ax.grid(axis="y"); ax.set_axisbelow(True)

    ax = axes[1]
    pairs = j.amb_l_lab - j.amb_l_fea
    order = np.argsort(pairs.to_numpy())
    y = np.arange(len(j))
    ax.hlines(y, j.amb_l_fea.to_numpy()[order], j.amb_l_lab.to_numpy()[order],
              color=LIGHT, lw=0.8, zorder=2)
    ax.scatter(j.amb_l_fea.to_numpy()[order], y, s=11, marker="^",
               color=MID, zorder=3, label="feature noise")
    ax.scatter(j.amb_l_lab.to_numpy()[order], y, s=11, marker="o",
               color=INK, zorder=3, label="label flips")
    ax.set_yticks([])
    ax.set_xlabel("ambiguity")
    ax.set_ylabel("datasets, ordered by the gap")
    ax.set_title("(b) per dataset, same $n$ and same accuracy", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x"); ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(FIGS / "fig2_mechanism.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    d = ranked(ROOT / "results" / "multiplicity_panel_fixedval.csv")
    xs = d.groupby("rank").n_train.median().reindex(range(1, 7)).to_numpy()
    fig1(d, xs)
    fig2()
    print(f"wrote {FIGS/'fig1_rule.pdf'}")
    print(f"wrote {FIGS/'fig2_mechanism.pdf'}")
    print(f"x axis (median n per rank): {[int(v) for v in xs]}")


if __name__ == "__main__":
    main()
