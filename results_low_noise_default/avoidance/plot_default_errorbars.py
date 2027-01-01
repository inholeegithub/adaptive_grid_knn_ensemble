"""Compare the previous and current Joint Scan defaults on the same scan conditions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = ("baseline", "low_noise_only")
BLUE, ORANGE = "#2C598D", "#BC470C"
INK, MUTED, GREEN = "#122E45", "#455E72", "#14684A"
FILL = "#E2F3E9"
COLUMNS = ["cohort", "field_id", "block", "kind", "model", "snr", "band", "count", "sigma"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip", dtype={"snr":str})


def original_data(repo):
    from plot_avoidance import COHORTS, read_data
    result, selected = [], []
    for cohort in COHORTS:
        old = read_data(repo/"results_adaptive_by_type", cohort)
        a = old["adaptive"]
        b = read(repo/"results_stage_validation"/"raw"/f"{cohort}.csv").set_index("run_id").sort_index()
        assert a.index.equals(b.index)
        for key in COLUMNS + ["noise_est_pct"]:
            assert a[key].eq(b[key]).all(), key
        threshold = a.kind.map({"real": .40, "complex": .50})
        use_spatial = a.noise_est_pct.le(threshold)
        chosen = pd.concat([a[~use_spatial], b[use_spatial]]).sort_index()
        chosen["selected"] = chosen.policy
        chosen["policy"] = "low_noise_only"
        for k in (5,10):
            chosen[f"est{k}_joint"] = (chosen[f"est{k}_A_pct"] >= 50) & (chosen[f"est{k}_E_pct"] <= 1)
        selected.append(chosen)
        result.append(old["baseline"])
    return [pd.concat(x).sort_index() for x in (result,selected)]


def verify_runs(base, expected, source):
    """Validate the direct default replay against both the old pairing and selected paths."""
    actual = read(source).set_index("run_id").sort_index()
    assert len(actual)==9600 and actual.index.is_unique
    assert base.index.equals(actual.index) and expected.index.equals(actual.index)
    for key in COLUMNS:
        assert base[key].eq(actual[key]).all(),key
    assert actual.cutoff_pct.eq(actual.kind.map({"real":.40, "complex":.50})).all()
    assert actual.groupby(["cohort","field_id"]).size().eq(16).all()
    assert actual.groupby(["cohort","kind","model","snr"]).size().eq(300).all()
    assert actual.callback_reads.eq(actual.measured).all()
    assert actual.groupby("cohort").block.nunique().eq(165).all()
    for key in ("selected","stage","measured","route_sha256","readings_sha256","stop","validation_n"):
        assert actual[key].eq(expected[key]).all(), key
    assert np.allclose(actual.noise_est_pct, expected.noise_est_pct, rtol=0, atol=1e-10)
    for k in (5,10):
        for key, name in (("N","N"),("A","A_pct"),("E","E_pct"),("J","joint")):
            target=f"est{k}_{name}"
            actual[target] = actual[f"{key}{k}"]
            assert np.allclose(actual[target],expected[target],rtol=0,atol=1.e-7 if key=="E" else 1.e-10)
    actual["policy"] = "low_noise_only"
    return actual


def aggregate(base, current, study):
    from plot_avoidance import points
    from plot_avoidance_errorbars import UPPER, bootstrap_design
    labels = ["≤0.2"] + [f"{a:g}–{b:g}" for a,b in zip(UPPER[:-2],UPPER[1:-1])] + [">5"]
    # Each resampled unit keeps both methods, field types, models and all noise levels.
    ids, weights = bootstrap_design(base)
    n_units = weights.shape[1]
    assert n_units == 330 and weights.shape[0] == 10000
    records, totals, paired = [], [], []
    for k in (5,10):
        comparisons = []
        for policy, data in zip(METHODS,(base,current)):
            error, avoidance, passed = points(data,k)
            bins = np.searchsorted(UPPER,error,side="left")
            n = np.zeros((n_units,len(UPPER)))
            sums = np.zeros_like(n)
            np.add.at(n,(ids,bins),1)
            np.add.at(sums,(ids,bins),avoidance)
            n_draw = weights @ n
            assert np.all(n_draw>0) and n.sum()==9600
            lower, upper = np.percentile((weights@sums)/n_draw,[2.5,97.5],axis=0)
            for j, ceiling in enumerate(UPPER):
                mask = bins==j
                y = avoidance[mask]
                records.append(dict(k=k, policy=policy, bin_id=j+1, error_bin_pct=labels[j],
                    lower_pct=0. if j==0 else UPPER[j-1], lower_inclusive=int(j==0),
                    upper_inclusive_pct=ceiling, scans=len(y), blocks=np.count_nonzero(n[:,j]),
                    fields=data.loc[mask,"field_id"].nunique(), mean_A_pct=y.mean(),
                    ci95_low_pct=lower[j], ci95_high_pct=upper[j], median_A_pct=np.median(y),
                    negative_A_n=(y<0).sum(), joint_n=passed[mask].sum()))
            for group in ("all","real","complex"):
                use=np.ones(len(data),dtype=bool) if group=="all" else data.kind.eq(group).to_numpy()
                totals.append(dict(k=k,policy=policy,kind=group,scans=use.sum(),
                    mean_readings=data.loc[use,"measured"].mean(), mean_A_pct=avoidance[use].mean(),
                    median_A_pct=np.median(avoidance[use]),negative_A_n=(avoidance[use]<0).sum(),
                    error_pass_n=(error[use]<=1.).sum(),joint_n=passed[use].sum(),joint_pct=100*passed[use].mean()))
            comparisons.append((passed.astype(float)*100,avoidance))
        for metric,previous,new in zip(("joint_pct","mean_A_pct"),*comparisons):
            diff=new-previous
            by_block=np.bincount(ids,weights=diff,minlength=n_units)
            draws=(weights@by_block)/(weights@n.sum(axis=1))
            paired.append(dict(k=k,metric=metric,new_minus_previous_pp=diff.mean(),
                ci95_low_pp=np.percentile(draws,2.5),ci95_high_pp=np.percentile(draws,97.5)))
    bins=pd.DataFrame(records)
    assert bins.groupby(["policy","k"]).scans.sum().eq(9600).all()
    old=read(study/"avoidance_by_nrmse_bin.csv").query("policy=='baseline'").sort_values(["k","bin_id"])
    same=bins[bins.policy.eq("baseline")].sort_values(["k","bin_id"])
    for key in ["scans","fields","blocks","mean_A_pct","ci95_low_pct","ci95_high_pct","joint_n","negative_A_n"]:
        np.testing.assert_allclose(old[key],same[key],rtol=0,atol=1e-8)
    return bins,pd.DataFrame(totals),pd.DataFrame(paired)


def line(fig,x0,x1,y,color="#CDDAE3",lw=.8):
    fig.add_artist(Line2D([x0,x1],[y,y],color=color,lw=lw,transform=fig.transFigure))


def chart(bins,totals,k,out,dpi):
    d = bins.loc[bins.k.eq(k)]
    summary = totals.loc[totals.kind.eq("all") & totals.k.eq(k)].set_index("policy")
    fig=plt.figure(figsize=(14,8),facecolor="white")
    l,r = .111,.971
    ax=fig.add_axes([l,.306,r-l,.457])
    x=np.arange(12)
    ticks=[-50,-25,0,25,50,75,100] if k==5 else [50,60,70,80,90,100]
    limits=(-50,102) if k==5 else (46,101)
    ax.set(xlim=(-.5,11.5),ylim=limits)
    ax.set_yticks(ticks)
    ax.set_xticks(x,d.loc[d.policy.eq("baseline"),"error_bin_pct"].tolist())
    ax.xaxis.set_minor_locator(FixedLocator(x[:-1]+.5))
    ax.set_axisbelow(True)
    ax.fill_between([-.5,4.5],50,100,color=FILL,lw=0,zorder=0)
    ax.grid(axis="y",color="#CFDCE5",lw=.75)
    ax.grid(axis="x",which="minor",color="#DDE6ED",lw=.55)
    for s in ("top","right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom","left"):
        ax.spines[s].set_color("#A3B8C9")
    ax.axhline(50,color=GREEN,ls=(0,(4,3)),lw=1.3)
    ax.axvline(4.5,color=GREEN,ls=(0,(4,3)),lw=1.3)
    if k==5:
        ax.axhline(0,color="#7892A8",lw=1.0)
    ax.tick_params(axis="both",which="both",labelsize=11.3,colors=MUTED,pad=8,length=0)
    ax.get_yticklabels()[ticks.index(50)].set(color=GREEN,weight="bold")
    ax.set_ylabel(rf"Mean measurement avoidance $A_{{{k}}}$ (%)",fontsize=13.4,labelpad=10,color=INK)
    ax.set_xlabel(rf"Observed output NRMSE at $k={k}$ (%)",fontsize=13.1,labelpad=9,color=INK)
    legend=[]
    for i,(name,color,marker,offset,short) in enumerate([
            ("Previous default (baseline)", BLUE,"o",-.146,"Previous"),
            ("New default (noise cutoffs 0.40% real, 0.50% complex)", ORANGE,"D",.146,"New")]):
        part=d.loc[d.policy.eq(METHODS[i])].sort_values("bin_id")
        y=part.mean_A_pct.to_numpy()
        lo,hi=part.ci95_low_pct.to_numpy(),part.ci95_high_pct.to_numpy()
        assert limits[0]<lo.min() and limits[1]>hi.max()
        face="white" if i==0 else color
        ax.errorbar(x+offset,y,yerr=np.array([y-lo,hi-y]),fmt=marker,ls="none",
                    markersize=6.6 if i==0 else 6.0,markeredgewidth=1.55,
                    color=color,markerfacecolor=face,capsize=5.6,elinewidth=1.65,zorder=3)
        legend.append(Line2D([],[],color=color,marker=marker,markersize=7.3,linestyle="none",
                             markerfacecolor=face,markeredgewidth=1.65,label=name))
        ypos=.162-i*.039
        fig.text(l-.012,ypos,short+"  $n$",fontsize=11,color=color,ha="right",va="center",weight="medium")
        for j,total in enumerate(part.scans):
            fig.text(l+(r-l)*(j+.5)/12,ypos,f"{total:,}",ha="center",va="center",fontsize=10.9,color=color)
    legend.append(Patch(facecolor=FILL,edgecolor=GREEN,lw=.8,label="Target  ·  NRMSE ≤ 1% and avoidance ≥ 50%"))
    fig.text(.035,.92,rf"Measurement avoidance $A_{{{k}}}$ vs. output NRMSE",fontsize=21.8,
             weight="bold",color=INK,va="center")
    fig.text(.036,.865,"600 synthetic fields   ·   Multi-KNN and Multi-RBF   ·   9,600 scans per rule",
             color=MUTED,va="center",fontsize=12.5)
    fig.text(.97,.949,"Scans meeting both targets",ha="right",va="center",fontsize=11.5,color=MUTED)
    rate=summary["joint_pct"]
    fig.text(.838,.889,f"{rate['baseline']:.2f}%",color=BLUE,ha="right",va="center",fontsize=19,weight="bold")
    fig.text(.862,.889,"→",color=MUTED,ha="center",va="center",fontsize=19)
    fig.text(.971,.889,f"{rate['low_noise_only']:.2f}%",color=ORANGE,ha="right",va="center",fontsize=19,weight="bold")
    line(fig,.035,.971,.835)
    fig.legend(handles=legend,loc="center left",bbox_to_anchor=(.028,.802),ncol=3,
               fontsize=11.4,frameon=False,labelcolor=INK,columnspacing=2.1,handlelength=1.35,handletextpad=.6)
    line(fig,.035,.971,.094)
    fig.text(.035,.061,"Points show bin means. Error bars show pointwise 95% confidence intervals from 10,000 stratified block bootstrap samples.",
             fontsize=10.8,color=INK,va="center")
    fig.text(.035,.029,"Bins include the upper endpoint. Counts include negative avoidance and scans that reached a stage or measurement limit.",
             fontsize=10.6,color=MUTED,va="center")
    fig.savefig(out/f"A{k}_vs_NRMSE_errorbars.png",facecolor="white",dpi=dpi)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=HERE.parents[1])
    parser.add_argument("--scans",type=Path,default=HERE/"default_scans.csv")
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--dpi",type=int,default=300)
    args=parser.parse_args()
    if not __debug__:
        parser.error("Use Python with assertions enabled.")
    repo=args.repo.resolve()
    study=repo/"results_adaptive_by_type"
    sys.path.insert(0,str(study))
    base, expected=original_data(repo)
    current=verify_runs(base,expected,args.scans)
    bins,totals,paired=aggregate(base,current,study)
    args.out.mkdir(exist_ok=True,parents=True)
    for k in (5,10):
        chart(bins,totals,k,args.out,args.dpi)
    for name,table in (("avoidance_by_nrmse_bin",bins),("overall",totals),("paired_changes",paired)):
        table.to_csv(args.out/f"{name}.csv",index=False,encoding="utf-8-sig",float_format="%.12g")
    from plot_avoidance_errorbars import DRAWS, SEED
    meta = {
        "baseline_controller": json.loads((study/"raw/protocol.json").read_text())["program"]["scan_7stage_retrain.py"],
        "default_controller": json.loads((repo/"results_low_noise_default/script_audit.json").read_text())["controller_sha256"],
        "default_scans_sha256": digest(args.scans),
        "control_sources_sha256": {name: digest(study/"raw"/f"{name}.csv") for name in ("discovery","holdout")},
        "cutoffs_pct": {"real":0.40,"complex":0.50},
        "selected_routes": {key:int(n) for key,n in current.selected.value_counts().items()},
        "matching_run_ids": len(current), "cohorts": ["discovery","holdout"], "scene_blocks":330,
        "bootstrap_replicates": DRAWS, "bootstrap_seed": SEED,
        "target": "A_k >= 50% and E_out(k) <= 1% for the same scan and output grid",
    }
    (args.out/"sources.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(totals[totals.kind.eq("all")].round(5).to_string(index=False))
    print(paired.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
