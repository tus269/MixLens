"""Figure for the paper, drawn from stored aggregates (results/routing/test_results.json); does not read the test set.

    python scripts/plot_paper_figures.py

Each line joins the small model alone (0%), the stored budgets and the LLM alone (100%). Writes results/figures/routing_curves.pdf.
"""
from __future__ import annotations

import argparse
import json
import pathlib

MODEL_NAME = {"phobert": "PhoBERT", "xlmr": "XLM-R"}


def points(rows: dict, name: str) -> tuple[list[float], list[float]]:
    """(actual % sent to the LLM, macro-F1), in increasing order, with both end points."""
    ref = rows["_reference"]
    pts = sorted((100 * p["rate"], p["f1"]) for p in rows[name]["at_budget"])
    pts = [(0.0, ref["B0"]["f1"]), *pts, (100.0, ref["B1"]["f1"])]
    return [x for x, _ in pts], [y for _, y in pts]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results/routing/test_results.json"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/figures/routing_curves.pdf"))
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "font.size": 9,
                         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
    t = json.loads(args.results.read_text(encoding="utf-8"))
    sm = t["seed_mean"]
    fig, axes = plt.subplots(1, len(sm), figsize=(4.8, 2.15), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], sorted(sm)):
        for name, lab, st in ((t["rconf"][m], "R-conf", dict(color="#0072B2", marker="o")),
                              ("R-full", "R-full", dict(color="#D55E00", marker="s", linestyle="--")),
                              ("B7", "R-mix", dict(color="#009E73", marker="^", linestyle="-.")),
                              ("B2", "Random", dict(color="#777777", marker="x", linestyle=":"))):
            ax.plot(*points(sm[m], name), label=lab, linewidth=1.1, markersize=3.6, **st)
        ax.set_title(MODEL_NAME.get(m, m), fontsize=9)
        ax.set_xlabel("Comments sent to the LLM (%)")
        ax.grid(axis="y", linewidth=0.3, color="#cccccc")
        ax.tick_params(width=0.6, length=2.5)
    axes[0][0].set_ylabel("Macro-F1")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
