"""Plot the matched Multi-RBF noise series from a summary CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
BLUE, RUST, INK, SUBTLE = "#006C9A", "#BD501D", "#163249", "#486075"


def plot(folder, seed_base=202600):
    with (folder/"summary.csv").open(encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if int(row["seed_base"]) == seed_base]
    by_rule = {rule:sorted([r for r in rows if r["rule"] == rule], key=lambda r:int(r["snr_db"]))
               for rule in ("stagewise", "continuous_noise")}
    db = [int(r["snr_db"]) for r in by_rule["stagewise"]]
    assert db == [30, 35, 40, 45, 50] == [int(r["snr_db"]) for r in by_rule["continuous_noise"]]
    assert all(int(r["scans"]) == 35 for r in rows)
    plt.rcParams.update({"font.size":10, "font.family":"DejaVu Sans", "text.color":INK,
                         "axes.labelcolor":SUBTLE, "xtick.color":SUBTLE, "ytick.color":SUBTLE,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.edgecolor":"#CCD8E0"})
    fig, axes = plt.subplots(2,4,figsize=(14.8,7.25))
    fig.subplots_adjust(left=.055, right=.985, top=.78, bottom=.17, hspace=.53, wspace=.26)
    fig.text(.055,.928,"How noise changes the scan",size=22,weight="bold")
    fig.text(.055,.877,f"Complex cases 6–12   /   Multi-RBF   /   35 paired scans per SNR   /   Seed base {seed_base}",color=SUBTLE, size=11)
    panels = [
        ("Total readings (thousands)", "readings_total", (0,130), [0,40,80,120], None),
        ("Median avoidance (%)  ·  k = 5", "median_A5_pct", (0,105), [0,25,50,75,100], 50),
        ("Median NRMSE (%)  ·  k = 5", "median_NRMSE5_pct", (.09,6), [.1,.3,1,3], 1),
        ("Joint pass rate (%)  ·  k = 5", "joint5_pct", (-4,105), [0,25,50,75,100], None),
        ("Confirmed convergence (%)", "converged", (-4,105), [0,25,50,75,100], None),
        ("Median avoidance (%)  ·  k = 10", "median_A10_pct", (0,105), [0,25,50,75,100], 50),
        ("Median NRMSE (%)  ·  k = 10", "median_NRMSE10_pct", (.09,6), [.1,.3,1,3], 1),
        ("Joint pass rate (%)  ·  k = 10", "joint10_pct", (-4,105), [0,25,50,75,100], None)]
    for ax,(title,key,ylim,ticks,limit) in zip(axes.flat,panels):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
        ax.set_xticks(db)
        ax.set_xlim(28.9,51.1)
        if "NRMSE" in key:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(ylim)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _:f"{y:g}"))
        ax.tick_params(which="both", length=0, labelsize=9, pad=6)
        ax.grid(axis="y", linewidth=.75, color="#E0E7EB")
        if limit:
            ax.axhline(limit, color="#798C99", linewidth=1, linestyle=(0,(3,3)))
        for rule, group in by_rule.items():
            baseline = rule=="stagewise"
            style = dict(color=RUST,marker="s",ms=8,mfc="white",mew=1.7,ls="--",label="Existing filter") if baseline else dict(
                color=BLUE,marker="o",ms=5.8,mew=0,label="Continuous adjustment")
            ys = [float(r[key])*(.001 if key=="readings_total" else 100/int(r['scans']) if key=="converged" else 1)
                  for r in group]
            ax.plot(db,ys,linewidth=2.1,**style)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.965),
               ncol=2,frameon=False,fontsize=11,handlelength=2.8,columnspacing=1.8)
    fig.text(.52,.088,"Signal-to-noise ratio (dB)",weight="bold",fontsize=11,ha="center")
    fig.text(.52,.032,"A joint pass requires at least 50% avoidance and at most 1% NRMSE on the same grid.   "
             "Dashed gray lines mark these thresholds.   NRMSE uses a logarithmic scale.",
             color=SUBTLE,fontsize=10,ha="center")
    out = "noise_comparison.png" if seed_base==202600 else f"noise_comparison_{seed_base}.png"
    fig.savefig(folder/out, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--seed-base", type=int, default=202600)
    options=parser.parse_args()
    plot(options.output, options.seed_base)
