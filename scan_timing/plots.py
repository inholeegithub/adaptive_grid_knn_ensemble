"""Render the measured shares and timing distributions as English research figures."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from summarize import load, vals

INK = "#172F43"
MUTED = "#4C6677"
GROUPS = (("real", "Multi-KNN"), ("real", "Multi-RBF"),
          ("complex", "Multi-KNN"), ("complex", "Multi-RBF"))
COLORS = ("#285A90", "#76B8E0", "#12948B", "#DBA431", "#C4634F", "#8C70AD", "#B4BFC7")
KEYS = ("group_fft_ms", "group_spectral_rest_ms", "group_interpolation_ms", "phase_ms",
        "group_ensemble_ms", "group_selection_ms", "other_ms")
LABELS = ("FFT", "Other spectral work", "Interpolation", "Phase", "Ensemble", "Point selection", "Other")


def layout(title, subtitle):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "text.color":INK,
                         "axes.labelcolor":INK, "xtick.color":MUTED, "ytick.color":INK,
                         "axes.titleweight":"bold", "axes.titlelocation":"left",
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.bottom":False, "axes.spines.left":False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.4))
    fig.subplots_adjust(left=.076, right=.947, top=.805, bottom=.071, wspace=.24, hspace=.32)
    fig.text(.045,.946,title,weight="bold",size=20)
    fig.text(.046,.912,subtitle,color=MUTED,size=11.5)
    for ax, (mode, model), letter in zip(axes.flat, GROUPS, "ABCD"):
        ax.set_title(f"{letter}    {mode.capitalize()}  /  {model}", pad=14, fontsize=13)
        ax.set_yticks(range(12), [f"{j:02}" for j in range(1,13)])
        ax.set_ylim(11.65,-.7)
        ax.tick_params(axis="both",length=0, pad=5, labelsize=9)
        ax.set_ylabel("Case", fontsize=10, color=MUTED)
    return fig, axes


def select(rows, mode, model):
    return sorted([r for r in rows if r["mode"] == mode and r["model"] == model],
                  key=lambda e:int(e["case"]))


def allocation(folder):
    data = load(folder,"components_mean")
    if len(data) != 48:
        raise ValueError("The four-panel figures require all 12 cases.")
    fig, axes = layout("Joint Scan    /    Where computation time goes",
                       "Shares of measured processing time by case. Reader calls excluded. Right labels give the instrumented mean per scan.")
    fig.legend(handles=[Patch(fc=c,label=l) for c,l in zip(COLORS,LABELS)], loc="upper left",
               bbox_to_anchor=(.04,.892), ncol=7, frameon=False, columnspacing=1.55, handlelength=1.3)
    for ax, (mode, model) in zip(axes.flat, GROUPS):
        rows = select(data, mode, model)
        for row in rows:
            row["other_ms"] = float(row["group_remaining_ms"])-float(row["phase_ms"])
        totals = np.asarray(vals(rows,"profile_mean_ms"))
        left = np.zeros(len(totals))
        for key, color in zip(KEYS,COLORS):
            part = 100*np.asarray(vals(rows,key))/totals
            ax.barh(range(12), part, height=.67, left=left, color=color, linewidth=0)
            left += part
        np.testing.assert_allclose(left, 100, atol=1.e-6)
        for i, value in enumerate(totals):
            ax.text(114, i, f"{value:.1f}", va="center", ha="right", fontsize=9)
        ax.text(114, -1.26, "ms", ha="right", color=MUTED, fontsize=9)
        ax.set_xlim(0,115)
        ax.set_xticks(np.arange(0,101,25),[f"{n}%" for n in range(0,101,25)])
    fig.text(.046,.018,"Six profiled runs per condition   /   k = 20 input, k = 10 output   /   Hybrid with reuse   /   OpenBLAS, one thread", color=MUTED)
    fig.savefig(folder/"cost_shares.png", dpi=175, facecolor="white")
    plt.close(fig)


def totals(folder):
    data = load(folder,"summary")
    fig, axes = layout("Processing time per scan    /    Core and full application",
                      "Medians and interquartile ranges, excluding the measurement function. The full application includes the core.")
    fig.legend(handles=[plt.Line2D([], [], linestyle="none", marker=z, color=c, label=l, markersize=7)
                        for z,c,l in [("o",COLORS[0],"Joint Scan with target reconstruction"),
                                      ("D",COLORS[4],"Full application with ensemble maps and refitting")]],
               loc="upper left", bbox_to_anchor=(.037,.895), ncol=2, frameon=False, columnspacing=2)
    for ax, (mode, model) in zip(axes.flat, GROUPS):
        rows=select(data,mode,model)
        ax.set_xscale("log")
        ax.set_xlim(2.7,40000)
        ax.set_xticks([10,100,1000,10000], ["10 ms","100 ms","1 s","10 s"])
        ax.minorticks_off()
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#DDE5EA",linewidth=.8)
        ax.hlines(range(12),vals(rows,"core_ms"),vals(rows,"full_ms"),color="#B9C8D3",lw=1.5)
        for k,mark,color in [("core","o",COLORS[0]),("full","D",COLORS[4])]:
            center = np.array(vals(rows,k+"_ms"))
            err = [center-vals(rows,k+"_q1_ms"),vals(rows,k+"_q3_ms")-center]
            ax.errorbar(center, range(12), xerr=err, fmt=mark, ms=5.0, color=color, capsize=3.5)
    fig.text(.046,.018,"Logarithmic time scale   /   Six core runs and three full runs per condition   /   No reference scoring, plotting or file export",color=MUTED)
    fig.savefig(folder/"processing_time.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    d = parser.parse_args().directory
    allocation(d)
    totals(d)
