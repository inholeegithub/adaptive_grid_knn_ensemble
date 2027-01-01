"""Plot A_k against measured output-grid NRMSE for the paired Joint Scan study."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd


COHORTS = {"discovery": "Discovery cohort", "holdout": "Holdout cohort"}
POLICIES = {"baseline": "Baseline", "adaptive": "Type-specific adaptive"}
INK = "#142D43"
MUTED = "#476078"
REAL = "#1269A7"
COMPLEX = "#CC4D13"
REGION = "#E0F3E9"
RULE = "#117553"
N = 4800


def read_data(root, cohort):
    raw = pd.read_csv(root / "raw" / f"{cohort}.csv", float_precision="round_trip",
                      encoding="utf-8-sig")
    if (len(raw) != 2*N or not raw["cohort"].eq(cohort).all()
            or raw.duplicated(["policy", "run_id"]).any()
            or set(raw["policy"]) != set(POLICIES)):
        raise ValueError(f"Expected two paired sets of {N} scans for {cohort}")
    runs = {p: raw[raw.policy == p].set_index("run_id").sort_index() for p in POLICIES}
    if not runs["baseline"].index.equals(runs["adaptive"].index):
        raise ValueError("Missing paired conditions")
    for key in ("kind", "model", "snr", "field_id"):
        if not runs["baseline"][key].equals(runs["adaptive"][key]):
            raise ValueError(f"Mismatch in paired {key}")
    return runs


def points(frame, k):
    prefix = f"est{k}_"
    e = frame[prefix + "E_pct"].to_numpy()
    a = frame[prefix + "A_pct"].to_numpy()
    expected = 100 * (1 - frame.measured / frame[prefix + "N"])
    passed = (e <= 1) & (a >= 50)
    if (not np.isfinite([a, e]).all() or (e < 0).any() or (a > 100).any()
            or not np.allclose(a, expected, rtol=0, atol=1e-10)
            or not np.array_equal(passed, frame[prefix + "joint"])):
        raise ValueError(f"Invalid measurements or mismatched output grid for k={k}")
    return e, a, passed


def axes_limits(ax, k, full):
    if full:
        ax.set_xscale("symlog", linthresh=1, linscale=2.1)
        ax.set_yscale("symlog", linthresh=100, linscale=2.0)
        ax.set_xlim(-0.03, 30000)
        ax.set_ylim(-1900 if k == 5 else -380, 145)
        xticks = [0, .5, 1, 10, 100, 1000, 10000]
        yticks = ([-1500, -500] if k == 5 else [-300]) + [-100, -50, 0, 50, 100]
        ax.axhline(0, color="#9AADB9", lw=.8, zorder=1)
    else:
        ax.set_xlim(-.06, 5.06)
        ax.set_ylim(-2, 103)
        xticks, yticks = list(range(6)), [0, 25, 50, 75, 100]
    for axis, ticks in ((ax.xaxis, xticks), (ax.yaxis, yticks)):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,g}".replace("-", "−")))
    ax.fill_between([0, 1], 50, 100, color=REGION, lw=0, zorder=0)
    ax.grid(which="major", color="#DCE5EC", lw=.65, zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(1, color=RULE, lw=1.25, ls=(0, (4, 3)), zorder=2.3)
    ax.axhline(50, color=RULE, lw=1.25, ls=(0, (4, 3)), zorder=2.3)
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#9BAEBB")
    ax.tick_params(axis="both", length=0, labelsize=10, colors=MUTED, pad=6)
    for tick, label in zip(ax.get_xticks(), ax.get_xticklabels()):
        if tick == 1:
            label.set(color=RULE, weight="bold")
    for tick, label in zip(ax.get_yticks(), ax.get_yticklabels()):
        if tick == 50:
            label.set(color=RULE, weight="bold")


def panel(ax, frame, k, policy, full, letter):
    e, a, good = points(frame, k)
    axes_limits(ax, k, full)
    show = np.ones(len(frame), dtype=bool) if full else ((e <= 5) & (a >= 0))
    if (not show[good].all() or np.max(e[show]) > ax.get_xlim()[1]
            or np.min(a[show]) < ax.get_ylim()[0]):
        raise ValueError("Axis limits omit points. Review the display range.")
    kind = frame.kind.to_numpy()
    if len(frame) != N or (kind == "real").sum() != N//2 or (kind == "complex").sum() != N//2:
        raise ValueError("Each panel requires equal numbers of real and complex scans")
    real, cmplx = show & (kind == "real"), show & (kind == "complex")
    ax.scatter(e[real], a[real], s=12, marker="o", color=REAL, linewidths=0,
               alpha=.39, zorder=3)
    ax.scatter(e[cmplx], a[cmplx], s=17, marker="^", facecolors="none",
               edgecolors=COMPLEX, linewidths=.80, alpha=.57, zorder=4)
    if full and e.max() > 50:
        pos = np.argmax(e)
        x, y = e[pos], a[pos]
        ax.scatter([x], [y], s=52, facecolors="none", edgecolors=INK, linewidths=1, zorder=5)
        rightmost = x > 1000
        ax.annotate(f"{frame.field_id.iloc[pos]}   ·   {x:,.1f}% error", xy=(x, y),
                    xytext=(-28 if rightmost else 24, -52), textcoords="offset points",
                    va="top", ha="right" if rightmost else "left", fontsize=10,
                    color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.),
                    arrowprops=dict(arrowstyle="-", lw=.9, color=INK, shrinkB=5))
    ax.text(0, 1.052, f"({letter})  {POLICIES[policy]}", transform=ax.transAxes,
            va="bottom", color=INK, fontsize=12.5, weight="bold")
    ax.text(1, 1.052, f"{good.sum():,}  ·  {100*good.mean():.2f}% meet both",
            transform=ax.transAxes, ha="right", va="bottom", color=RULE,
            fontsize=11, weight="bold")
    return dict(k=k, total=len(frame), shown=int(show.sum()), joint_n=int(good.sum()),
                joint_pct=100*good.mean(), negative_A=int((a < 0).sum()),
                high_error=int((e > 5).sum()), min_A=a.min(), max_E=e.max())


def draw(root, cohort, runs, full, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.3))
    fig.subplots_adjust(left=.092, right=.974, top=.785, bottom=.146,
                        hspace=.46, wspace=.19 if not full else .23)
    fig.text(.045, .943, "Measurement avoidance vs. output NRMSE",
             color=INK, weight="bold", fontsize=21)
    scope = "Full range" if full else "Detail near the accuracy threshold"
    fig.text(.046, .900, f"{COHORTS[cohort]}   /   {scope}   /   4,800 scans per method",
             fontsize=12.5, color=MUTED)
    legend = [Line2D([], [], marker="o", color=REAL, linestyle="none", markersize=7,
                     label="Real"),
              Line2D([], [], marker="^", markerfacecolor="none", color=COMPLEX,
                     linestyle="none", markeredgewidth=1.5, markersize=8, label="Complex"),
              Patch(facecolor=REGION, edgecolor=RULE, label="Both criteria met")]
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(.982, .904),
               frameon=False, ncol=3, handlelength=1.2, handletextpad=.55,
               columnspacing=1.65, labelcolor=INK, fontsize=11.5)
    stats = []
    for i, k in enumerate((5, 10)):
        for j, (policy, df) in enumerate(runs.items()):
            ax = axes[i, j]
            stat = panel(ax, df, k, policy, full, "abcd"[2*i+j])
            stats.append(dict(cohort=cohort, policy=policy, **stat))
            if j == 0:
                ax.set_ylabel(rf"Avoidance $A_{{{k}}}$ (%)", fontsize=12.5,
                              labelpad=9, color=INK)
            if i == 1:
                ax.set_xlabel(r"Output NRMSE $E_{\mathrm{out}}(k)$ (%)", fontsize=12,
                              labelpad=8, color=INK)
    fig.text(.046, .052,
             "Shaded region   •   Output NRMSE ≤ 1% and measurement avoidance ≥ 50% at the same k.",
             fontsize=11, color=INK)
    if full:
        note = "All scans are shown. Logarithmic spacing applies above 1% error and below −100% avoidance."
    else:
        note = ("Detail shows 0–5% error and 0–100% avoidance. Rates include all scans, "
                "even those outside this view or stopped at a limit.")
    fig.text(.046, .022, note, fontsize=10.5, color=MUTED)
    suffix = "_full" if full else ""
    fig.savefig(root / f"avoidance_vs_nrmse_{cohort}{suffix}.png",
                dpi=dpi, facecolor="white", metadata={"Title":f"{COHORTS[cohort]} | {scope}"})
    plt.close(fig)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                   help="Result directory with raw scan records and summary.csv")
    p.add_argument("--dpi", type=int, default=240)
    args = p.parse_args()
    summary = pd.read_csv(args.out / "summary.csv", encoding="utf-8-sig").set_index(["cohort", "policy"])
    rows = []
    for cohort in COHORTS:
        runs = read_data(args.out, cohort)
        detail = draw(args.out, cohort, runs, False, args.dpi)
        complete = draw(args.out, cohort, runs, True, args.dpi)
        for record, full in zip(detail, complete, strict=True):
            row = summary.loc[cohort, record["policy"]]
            k = record["k"]
            if (record["joint_n"] != row[f"joint{k}_n"] or full["joint_n"] != record["joint_n"]
                    or full["shown"] != row.n or not np.isclose(record["joint_pct"], row[f"joint{k}_pct"])):
                raise ValueError("Figure and summary do not agree")
            record["detail_shown"] = record.pop("shown")
            rows.append(record)
    pd.DataFrame(rows).to_csv(args.out / "figure_counts.csv", index=False, float_format="%.12g")
    print("Checked all eight panels against summary.csv and saved both views of both cohorts.")


if __name__ == "__main__":
    main()
