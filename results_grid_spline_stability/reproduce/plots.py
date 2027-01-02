"""Static comparison figures from paired scans; no acquisition is done here."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter,MaxNLocator
root=Path('out')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titleweight':'semibold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#b8cad5','axes.labelcolor':'#30475a','text.color':'#172e42',
    'xtick.color':'#30475a','ytick.color':'#30475a','ytick.major.size':0,'xtick.major.size':0})
colors=('#566e88','#067769')
def plotpair(frame,xcol,order,names,panels,heading,sub,filename):
    fig,axs=plt.subplots(2,2,figsize=(12,7.45))
    fig.subplots_adjust(left=.079,right=.976,bottom=.095,top=.78,wspace=.20,hspace=.46)
    fig.text(.035,.942,heading,fontsize=18,weight='bold')
    fig.text(.035,.889,sub,fontsize=11,color='#456275')
    xx=np.arange(len(order))
    for i,(ax,(col,title,precision,limits,ref)) in enumerate(zip(axs.flat,panels)):
        ax.set_title(title,loc='left',fontsize=12,pad=12)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e2e9ee',lw=.8)
        ax.set_xticks(xx,names);ax.tick_params(pad=6)
        ax.set_xlim(-.53,len(order)-.47)
        if ref is not None:ax.axhline(ref,ls='--',lw=1.1,color='#ad582d',zorder=.8)
        if limits:ax.set_ylim(*limits)
        else:ax.set_ylim(bottom=0,top=max(1,1.23*frame[col].max()))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=col in ('M_mean','false_stop','J10')))
        if col=='M_mean':ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        for i,(tag,name) in enumerate([('old','31ad56b'),('new','Updated')]):
            r=frame[frame.version==tag].set_index(xcol).loc[order]
            values=r[col].to_numpy(float)
            bars=ax.bar(xx+(i-.5)*.41,values,.36,color=colors[i],label=name)
            ax.bar_label(bars,labels=[f'{v:{precision}}' for v in values],fontsize=9.4,padding=2,color=colors[i],bbox=dict(facecolor="white",edgecolor="none",pad=.1))
    handles,labels=axs[0,0].get_legend_handles_labels()
    if any(d[-1] is not None for d in panels):
        handles+=[Line2D([0],[0],ls='--',lw=1.2,color='#ad582d')]; labels+=['Performance threshold']
    fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.025,.873),ncol=3,frameon=False,fontsize=10)
    fig.savefig(root/filename,dpi=160,facecolor='white')
    plt.close(fig)

def density():
    f=pd.read_csv(root/'density/by_size.csv')
    f=f[f.policy=='continuous_noise']
    plotpair(f,'nominal_input',['native','320','321','563'],['Native','320','321','563'],
          [('M_mean','Mean number of measurements',',.0f',None,None),
           ('NRMSE10_median','Median NRMSE at k = 10 (%)','.3f',(0,2.06),1),
           ('A5_median','Median avoidance at k = 5 (%)','.1f',(-36,84),50),
           ('A10_median','Median avoidance at k = 10 (%)','.1f',(0,111),50)],
          'Effect of input grid size on spectral smoothing',
          'Continuous noise control   /   Complex Cases 6, 9 and 12   /   Multi-RBF   /   40 dB   /   15 scans per input size',
          'grid_density.png')
def noise_levels():
    f=pd.read_csv(root/'synthetic/by_snr.csv')
    f=f[f.policy=='continuous_noise']
    plotpair(f,'snr',['clean','50','40','30'],['Clean','50 dB','40 dB','30 dB'],
          [('M_mean','Mean number of measurements',',.0f',None,None),
           ('NRMSE10_median','Median NRMSE at k = 10 (%)','.3f',None,1),
           ('J5_pct','Joint pass rate at k = 5 (%)','.1f',(0,101),None),
           ('J10_pct','Joint pass rate at k = 10 (%)','.1f',(0,101),None)],
          'Measurement cost and accuracy on 300 synthetic fields',
          'Continuous noise control   /   Real and complex   /   Multi-KNN and Multi-RBF   /   1,200 paired scans per noise level',
          'synthetic_noise.png')
if __name__=='__main__':
    density()
    noise_levels()
