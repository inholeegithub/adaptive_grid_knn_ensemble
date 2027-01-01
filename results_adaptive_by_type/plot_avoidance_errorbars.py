"""Draw one observed output-error chart per k from the two paired scan cohorts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd

from plot_avoidance import COHORTS, POLICIES, points, read_data


UPPER = np.array([.2, .4, .6, .8, 1., 1.25, 1.5, 2., 3., 4., 5., np.inf])
DRAWS = 10_000
SEED = 614807
INK, MUTED, RULE = "#162F46", "#435B70", "#116749"
TARGET = "#E4F4EC"
STYLES = {
    "baseline": ("Baseline", "#385A81", "o", -.145),
    "adaptive": ("Adaptive", "#B44515", "D", .145),
}


def load_runs(root):
    counts = pd.read_csv(root / "figure_counts.csv").set_index(["cohort", "policy", "k"])
    frames = []
    for cohort in COHORTS:
        for policy, data in read_data(root, cohort).items():
            if (data.field_id.nunique() != 300 or data.block.nunique() != 165
                    or not data.groupby("field_id").size().eq(16).all()
                    or data.duplicated(["field_id", "model", "kind", "snr"]).any()):
                raise ValueError("Expected all 16 settings for each of 300 fields per cohort")
            for k in (5, 10):
                _, _, joint = points(data, k)
                previous = counts.loc[(cohort, policy, k)]
                if joint.sum() != previous.joint_n or len(joint) != previous.total:
                    raise ValueError("The paired scan counts differ from the original scatterplots")
            frames.append(data)
    return pd.concat(frames, ignore_index=True)


def bootstrap_design(data):
    """Resample paired scenes within each cohort, frequency band, defect count and width."""
    keys = ["cohort", "block"]
    strata = ["cohort", "band", "count", "sigma"]
    units = data[[*keys, *strata[1:]]].drop_duplicates().sort_values(keys).reset_index(drop=True)
    if len(units) != 330 or units.duplicated(keys).any():
        raise ValueError("Check scene blocks and strata")
    ids = pd.MultiIndex.from_frame(units[keys]).get_indexer(pd.MultiIndex.from_frame(data[keys]))
    rng = np.random.default_rng(SEED)
    weights = np.zeros((DRAWS, len(units)))
    for _, group in units.groupby(strata):
        n = len(group)
        weights[:, group.index] = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    if (ids < 0).any() or not np.all(weights.sum(axis=1) == len(units)):
        raise ValueError("Invalid block index or bootstrap multiplicity")
    return ids, weights


def summarize(data):
    ids, weights = bootstrap_design(data)
    rows = []
    for k in (5, 10):
        err, avoid, joint = points(data, k)
        bins = np.searchsorted(UPPER, err, side="left")
        for policy in STYLES:
            take = data.policy.eq(policy).to_numpy()
            cell = (ids[take], bins[take])
            n = np.zeros((weights.shape[1], len(UPPER)))
            total = np.zeros_like(n)
            np.add.at(n, cell, 1)
            np.add.at(total, cell, avoid[take])
            samples = weights @ n
            if np.any(samples == 0):
                raise ValueError("A bootstrap sample has an empty bin")
            means = (weights @ total) / samples
            lower, upper = np.percentile(means, [2.5, 97.5], axis=0)
            for j, ceiling in enumerate(UPPER):
                mask = take & (bins == j)
                vals = avoid[mask]
                q1, median, q3 = np.percentile(vals, [25, 50, 75])
                rows.append(dict(k=k, policy=policy, bin_id=j + 1,
                    nrmse_lower_pct=UPPER[j-1] if j else 0., lower_inclusive=int(j == 0),
                    nrmse_upper_inclusive_pct=ceiling, scans=len(vals),
                    fields=data.loc[mask, ["cohort", "field_id"]].drop_duplicates().shape[0],
                    blocks=np.count_nonzero(n[:, j]), mean_A_pct=vals.mean(),
                    ci95_low_pct=lower[j], ci95_high_pct=upper[j], sd_A_pp=vals.std(ddof=1),
                    q25_A_pct=q1, median_A_pct=median, q75_A_pct=q3,
                    joint_n=joint[mask].sum(), negative_A_n=(vals < 0).sum()))
    table = pd.DataFrame(rows)
    if not table.groupby(["policy", "k"]).scans.sum().eq(9600).all():
        raise ValueError("Some scans were lost while binning")
    return table


def draw(table, k, out, dpi):
    fig = plt.figure(figsize=(13.4, 7.5), facecolor="white")
    ax = fig.add_axes([.106, .307, .866, .465])
    x = np.arange(len(UPPER))
    threshold = np.flatnonzero(UPPER == 1)[0] + .5
    low, ticks = ((-50, [-50, -25, 0, 25, 50, 75, 100]) if k == 5
                  else (46, [50, 60, 70, 80, 90, 100]))
    high = 102 if k == 5 else 101
    ax.set(xlim=(-.5, len(x) - .5), ylim=(low, high))
    ax.fill_between([-.5, threshold], 50, 100, facecolor=TARGET, lw=0, zorder=0)
    ax.set_yticks(ticks)
    ax.xaxis.set_minor_locator(FixedLocator(x[:-1] + .5))
    ax.grid(axis="x", which="minor", color="#E4EBF0", lw=.65)
    ax.grid(axis="y", color="#D9E3EB", lw=.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#A0B1C0")
    ax.axhline(50, color=RULE, ls=(0, (4, 3)), lw=1.2)
    ax.axvline(threshold, color=RULE, ls=(0, (4, 3)), lw=1.2)
    if k == 5:
        ax.axhline(0, color="#8095A7", lw=.9)
    labels = ["≤0.2"] + [f"{a:g}–{b:g}" for a, b in zip(UPPER[:-2], UPPER[1:-1])] + [">5"]
    ax.set_xticks(x, labels)
    ax.tick_params(axis="both", which="both", labelsize=11, colors=MUTED, length=0, pad=8)
    for value, label in zip(ticks, ax.get_yticklabels()):
        if value == 50:
            label.set(color=RULE, weight="bold")
    ax.set_ylabel(rf"Mean avoidance $A_{{{k}}}$ (%)", color=INK, fontsize=13.5, labelpad=11)
    ax.set_xlabel(rf"Observed output NRMSE at $k={k}$ (%)", color=INK, fontsize=13, labelpad=9)
    handles = []
    left, _, width, _ = ax.get_position().bounds
    for i, (policy, (name, color, marker, dx)) in enumerate(STYLES.items()):
        part = table.loc[(table.k == k) & (table.policy == policy)].sort_values("bin_id")
        y = part.mean_A_pct.to_numpy()
        lo, hi = part.ci95_low_pct.to_numpy(), part.ci95_high_pct.to_numpy()
        if lo.min() <= low or hi.max() >= high or not ((lo <= y) & (y <= hi)).all():
            raise ValueError("Check plot bounds and error bars")
        face = color if i else "white"
        ax.errorbar(x + dx, y, yerr=np.array([y - lo, hi - y]), fmt=marker, ls="none",
                    markersize=5.8 if i else 6.4, color=color, markerfacecolor=face,
                    markeredgewidth=1.45, elinewidth=1.65, capsize=5.6, zorder=4)
        handles.append(Line2D([], [], marker=marker, markersize=7.5, linestyle="none",
                       markerfacecolor=face, markeredgewidth=1.6, color=color,
                       label=POLICIES[policy]))
        row = .159 - i * .038
        fig.text(left - .011, row, name + "  $n$", ha="right", va="center",
                 fontsize=10.8, weight="medium", color=color)
        for j, size in enumerate(part.scans):
            fig.text(left + width*(j+.5)/len(x), row, f"{size:,}", color=color,
                     fontsize=10.5, ha="center", va="center")
    handles.append(Patch(facecolor=TARGET, edgecolor=RULE, lw=.7,
                         label="NRMSE ≤ 1% and avoidance ≥ 50%"))
    fig.text(.036, .935, rf"Measurement avoidance vs. output NRMSE  ·  $k={k}$",
             color=INK, weight="bold", fontsize=20)
    fig.text(.037, .885, "600 synthetic fields   ·   Real and complex data   ·   Multi-KNN and Multi-RBF   ·   9,600 scans per method",
             color=MUTED, fontsize=12.2)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.029, .829), ncol=3,
               fontsize=11.6, frameon=False, labelcolor=INK, columnspacing=2,
               handlelength=1.3, handletextpad=.6)
    fig.add_artist(Line2D([.037, .973], [.091, .091], transform=fig.transFigure,
                         lw=.7, color="#D2DEE8"))
    fig.text(.037, .056, "Error bars show pointwise 95% confidence intervals for the mean from 10,000 stratified block bootstrap samples.",
             color=INK, fontsize=10.6)
    fig.text(.037, .023, "Bins include their upper endpoint. Counts retain scans with negative avoidance and those that reached a scan limit.",
             color=MUTED, fontsize=10.4)
    fig.savefig(out / f"A{k}_vs_NRMSE_errorbars.png", dpi=dpi, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--study", type=Path, default=root)
    parser.add_argument("--out", type=Path, default=root)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = summarize(load_runs(args.study))
    for k in (5, 10):
        draw(table, k, args.out, args.dpi)
    table.to_csv(args.out / "avoidance_by_nrmse_bin.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
