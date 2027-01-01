"""Create compact comparison tables and the cutoff sensitivity charts."""
import new_cohort as nc
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter

LABEL={"real":"실수","complex":"복소수"}
COLOR={"real":"#007a70","complex":"#474bb6"}
INK="#132a40"
MUTED="#485f74"
GRID="#d9e2ec"
MARK="#bc4809"
METRICS=(
    ("normal_pct","Normal convergence  (%)"),
    ("false_any_pct","False among normal stops, either k  (%)"),
    ("points_mean","Mean points per scan"),
    ("success_pct","Normal stop + both targets at both k  (%)"),
    ("mean_A5_pct",r"Mean avoidance  $A_5$  (%)"),
    ("mean_A10_pct",r"Mean avoidance  $A_{10}$  (%)"),
    ("joint5_pct",r"Joint pass at $k = 5$  (%)"),
    ("joint10_pct",r"Joint pass at $k = 10$  (%)"),
)


def chart(data,kind,out):
    selected=nc.LOCKED[kind]/100
    d=data.query("kind==@kind and group=='main' and cohort=='confirmation'").sort_values("threshold_pct")
    assert len(d)==9
    color=COLOR[kind]
    x=d.threshold_pct.to_numpy()
    j=nc.GRID.index(nc.LOCKED[kind])
    fig,axs=plt.subplots(4,2,figsize=(13.6,12.5))
    fig.subplots_adjust(left=.087,right=.972,bottom=.117,top=.864,wspace=.21,hspace=.81)
    fig.text(.036,.953,f"{kind.capitalize()} fields",fontsize=21,weight="bold",color=color)
    fig.text(.036,.923,"Independent test  /  300 scenes, 2 models, 4 noise levels  /  2,400 paired conditions per cutoff",
             color=MUTED,fontsize=12)
    fig.text(.036,.897,f"Preselected cutoff   {selected:.2f}%   •   orange markers",color=MARK,fontsize=11,weight="bold")
    for ax,(col,label) in zip(axs.flat,METRICS,strict=True):
        y=d[col].to_numpy()
        delta=np.ptp(y)
        floor=.1 if col!="points_mean" else 1.
        pad=max(.22*delta,floor*.5)
        low,hi=min(y)-pad,max(y)+pad
        if min(y)==0:
            low=-.08*(hi or 1)
        if delta<1.e-8:
            low,hi=(y[0]-floor,y[0]+floor) if y[0] else (-.009,.10)
        ax.set_ylim(low,hi)
        ax.set_xlim(.283,.717)
        ax.set_xticks(x,[f"{v:.2f}" for v in x])
        ax.yaxis.set_major_locator(MaxNLocator(4,min_n_ticks=2,steps=[1,2,2.5,5,10]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f" if col=="points_mean" or delta>2 else "%.2f"))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y",color=GRID,linewidth=.85)
        ax.axvline(selected,lw=1.25,color=MARK,alpha=.48,ls=(0,(3,3)))
        ax.plot(x,y,color=color,marker="o",markersize=5.3,lw=2.05)
        ax.scatter([selected],[y[j]],s=85,facecolor=MARK,edgecolor="white",linewidths=1.3,zorder=5)
        ax.tick_params(axis="both",colors=MUTED,labelsize=9.5,length=0,pad=5)
        ax.set_title(label,fontsize=12,color=INK,loc="left",weight="bold",pad=10)
        ax.set_title(f"{y[j]:,.2f}"+("" if col=="points_mean" else "%"),fontsize=12,color=MARK,
                     loc="right",weight="bold",pad=10)
    fig.text(.52,.064,"Stage 2 estimated noise cutoff  (%)",fontsize=12,weight="bold",color=INK,ha="center")
    fig.text(.036,.030,"Joint pass requires avoidance ≥ 50% and output NRMSE ≤ 1% on the same grid.   Each panel uses its own vertical scale.",
             fontsize=10.6,color=MUTED)
    fig.savefig(out/f"{kind}_thresholds.png",dpi=170,facecolor="white")
    plt.close(fig)


def stress(data,out):
    fig,axes=plt.subplots(2,2,figsize=(13.5,8.5))
    fig.subplots_adjust(left=.074,right=.966,bottom=.158,top=.758,wspace=.21,hspace=.53)
    fig.text(.036,.923,"Near the switching threshold",fontsize=21,color=INK,weight="bold")
    fig.text(.036,.88,"Independent test  /  600 paired scans per panel and noise setting  /  vertical lines mark preselected cutoffs",
             fontsize=11.5,color=MUTED)
    for i,kind in enumerate(("real","complex")):
        for j,(metric,descr) in enumerate([("success_n","Normal stop + both targets at both k"),("false_any_n","False stops at either k")]):
            ax=axes[j,i]
            t=nc.LOCKED[kind]/100
            ax.axvline(t,color="#929dad",lw=1.45,ls="--")
            for g,label,color,style in (("boundary","Actual noise fixed at 0.50%", "#2267aa","o-"),
                                        ("intermediate","Actual noise spread from 0.30% to 0.70%", "#b04c13","s--")):
                d=data.query("kind==@kind and cohort=='confirmation' and group==@g").sort_values("threshold_pct")
                x=d.threshold_pct.to_numpy()
                ax.plot(x,d[metric],style,color=color,label=label,markersize=6,lw=2.0)
            ax.set_xticks(x,[f"{v:.2f}" for v in x])
            ax.set_xlim(.28,.72)
            if j==1 or i==1:
                ax.set_ylim(bottom=-.45)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(axis="y",color=GRID,linewidth=.85)
            ax.tick_params(axis="both",colors=MUTED,labelsize=10,length=0,pad=5)
            ax.set_title(kind.capitalize()+"   /   "+descr,fontsize=12,color=INK,loc="left",weight="bold",pad=12)
            ax.set_ylabel("Scans",color=MUTED)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.028,.864),
               ncol=2,frameon=False,fontsize=11.5,labelcolor=INK)
    fig.text(.51,.080,"Stage 2 estimated noise cutoff  (%)",ha="center",fontsize=12,color=INK,weight="bold")
    fig.text(.036,.031,"Targets per grid (k = 5 and 10)   /   avoidance ≥ 50% and NRMSE ≤ 1%.   A false stop exceeds 1% NRMSE on at least one grid.",
             fontsize=10.5,color=MUTED)
    fig.savefig(out/"boundary_checks.png",dpi=170,facecolor="white")
    plt.close(fig)


def tables(s,out):
    cols=["cohort","group","kind","threshold_pct","n","improved_n","normal_n","normal_pct",
          "false5_n","false5_pct","false10_n","false10_pct","false_any_n","false_any_pct","points_mean",
          "mean_A5_pct","mean_A10_pct","joint5_pct","joint10_pct","success_n","success_pct","stage_mean"]
    s=s.sort_values(["cohort","group","kind","threshold_pct"],ascending=[True,True,False,True])
    s.loc[s.group.eq("main"),cols].to_csv(out/"main_comparison.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    lines=["# 추정 잡음 임계값별 비교","",
        "강조한 행은 기존 자료에서 선정한 후보이다. 주 실험과 추가 실험은 별도로 해석한다.","",
        "정상은 스캔이 정상 수렴으로 판정한 비율이다. 오판은 정상 판정 중 해당 출력 격자의 NRMSE가 1%를 초과한 비율이다. "
        "동시 만족은 전체 중 같은 격자에서 회피율 50% 이상과 NRMSE 1% 이하를 동시에 만족한 비율이다. "
        "마지막 열은 두 격자에서 모두 동시 만족하고 정상 판정까지 받은 건수다. 측정점 수와 회피율은 전체 스캔의 산술평균이다. "
        "측정점 수와 건수를 제외한 숫자는 % 단위이고 슬래시 좌우는 각각 k=5와 k=10이다. 정상 판정이 없으면 오판율은 —로 표기한다.",""]
    for cohort,group,name in [
        ("confirmation","main","독립 검증군 · 무잡음 및 50, 40, 30 dB"),
        ("selection","main","선정군 · 무잡음 및 50, 40, 30 dB"),
        ("confirmation","boundary","독립 검증군 · 실제 잡음 0.50% 고정"),
        ("selection","boundary","선정군 · 실제 잡음 0.50% 고정"),
        ("confirmation","intermediate","독립 검증군 · 실제 잡음 0.30~0.70% 구간별 표집")]:
        lines.extend(["## "+name,""])
        for kind in ("real","complex"):
            sub=s.query("cohort==@cohort and group==@group and kind==@kind")
            assert len(sub)==9
            lines.extend([f"### {LABEL[kind]} · 임계값당 {sub.n.iloc[0]:,}건","",
                "| 임계값 | 개선 적용 건수 | 정상 | 오판 5 / 10 | 평균 측정점 | 평균 A₅ / A₁₀ | 동시 만족 5 / 10 | 정상 및 양쪽 만족 건수 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for r in sub.itertuples():
                f=f"{r.false5_pct:.3f} / {r.false10_pct:.3f}" if r.normal_n else "—"
                tag=f"{r.threshold_pct:.2f}"
                if r.threshold_pct==nc.LOCKED[kind]/100:
                    tag="**"+tag+"**"
                lines.append(f"| {tag} | {r.improved_n:,} | {r.normal_pct:.3f} | {f} | {r.points_mean:,.2f} | "
                    f"{r.mean_A5_pct:.3f} / {r.mean_A10_pct:.3f} | {r.joint5_pct:.3f} / {r.joint10_pct:.3f} | "
                    f"{r.success_n:,} |")
            lines.append("")
    (out/"tables.md").write_text("\n".join(lines).rstrip()+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=nc.HERE)
    out=parser.parse_args().out.resolve()
    data=pd.read_csv(out/"summary.csv")
    tables(data,out)
    stress(data,out)
    for mode in ("real","complex"):
        chart(data,mode,out)
