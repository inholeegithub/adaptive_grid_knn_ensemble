"""Render numerical charts from saved data without running the simulator."""
from run_scans import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.ticker import FormatStrFormatter, MaxNLocator,LogLocator
from itertools import product
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#394a5c','axes.edgecolor':'#9aa9b6','xtick.color':'#394a5c','ytick.color':'#394a5c','axes.titlesize':11,'axes.titleweight':'bold','image.origin':'lower','axes.titlepad':9,'text.color':'#17324a','axes.titlecolor':'#17324a'})
colors=['#213752','#30659c','#178589','#55a875','#dfa13b','#cc5337','#9d3374']
def output_grid(arrays):
    x,y=arrays['x_k10'],arrays['y_k10']
    return s.ScanGrid((len(y),len(x)),x[[0,-1]],y[[0,-1]],prediction_only=True)

def raster(ax,grid,field,cm='viridis',norm=None,bar=True):
    im=grid.imshow(ax,field,cmap=cm,norm=norm)
    if bar:
        cb=ax.figure.colorbar(im,ax=ax,fraction=.058,pad=.03,format=FormatStrFormatter('%.2g'))
        cb.outline.set_visible(False)
        cb.locator=MaxNLocator(nbins=4)
        cb.update_ticks()
        cb.ax.tick_params(length=2,labelsize=8)
    grid.set_axes(ax,ticks=3)
def render(root,n,mode):
    folder=root/FOLDERS[mode]/f'case_{n:02d}'
    valid=mode==1
    fig,ax=plt.subplots(2,4 if valid else 3,figsize=(14 if valid else 11.8,8.25),gridspec_kw=dict(wspace=.38,hspace=.42),squeeze=False)
    fig.subplots_adjust(left=.10,right=.94 if valid else .90,bottom=.13,top=.80)
    title=f"Case {n:02d}   /   "+s.FUNCTION_NAMES[n]
    fig.text(.05,.962,title,fontsize=17,weight='bold')
    fig.text(.05,.916,'Validation   ·   Joint scan   /   k = 10' if valid else 'Measurement only   ·   Joint scan   /   k = 10',fontsize=12,color='#16726f',weight='bold')
    fig.text(.05,.878,'Real field in physical coordinates. Error is the absolute value of the full residual.' if valid else 'Real field in physical coordinates. Checks use fresh observations only.',fontsize=10)
    heads=['Sampling by stage','Reference','Joint reconstruction','Absolute error'] if valid else ['Sampling by stage','Joint reconstruction','Prediction checks']
    for j,label in enumerate(heads): ax[0,j].set_title(label)
    for i,(typ,m) in enumerate(product(['real'],s.BENCHMARK_MODELS)):
        fn=folder/ident(n,typ,m)
        doc=json.loads(fn.with_suffix('.json').read_text())
        d=doc['summary']
        with np.load(fn.with_suffix('.npz'),allow_pickle=False) as dat:
            grid=output_grid(dat)
            xy=dat['coords_xy']
            st=dat['stages']
            pred=dat['accelerated_k10']
            if valid: ref=dat['ground_truth_k10']
        a=ax[i,0]
        a.set_facecolor('#f4f7fa')
        for j in range(1,int(st.max())+1):
            x,y=xy[st==j].T
            a.scatter(x,y,color=colors[j-1],s=3.8 if len(st)<3000 else 2.2,alpha=.88,edgecolors='none',clip_on=False)
        grid.set_axes(a,ticks=3)
        a.set_ylabel(typ.title()+'   /   '+s.MODEL_NAMES[m],weight='bold',fontsize=10,labelpad=10)
        a.set_xlabel(f"{len(st):,} readings   ·   {d['stages']} stages")
        proj=np.real
        if valid:
            lim=Normalize(min(proj(ref).min(),proj(pred).min()),max(proj(ref).max(),proj(pred).max()))
            raster(ax[i,1],grid,proj(ref),norm=lim)
            raster(ax[i,2],grid,proj(pred),norm=lim)
            ax[i,1].set_xlabel(f"{pred.shape[1]} × {pred.shape[0]} output grid")
            ax[i,2].set_xlabel(f"Saved at k = 10     {d['A10_pct']:.2f}%")
            raster(ax[i,3],grid,np.abs(pred-ref),'magma')
            ax[i,3].set_xlabel(f"NRMSE     {d['target_nrmse_pct']:.5g}%")
        else:
            raster(ax[i,1],grid,proj(pred))
            ax[i,1].set_xlabel(f"{pred.shape[1]} × {pred.shape[0]}    ·    Saved {d['A10_pct']:.2f}%")
            b=ax[i,2]
            h=doc['stages']
            u=[r['stage'] for r in h]
            f=[r['f_max'] for r in h]
            v=[r['check_nrmse_pct'] for r in h]
            b.grid(axis='y',color='#e3ecf0')
            b.set_yscale('log')
            b.plot(u,v,'o-',color='#215b9b',ms=4.5,lw=1.65)
            b.set(xlim=(.8,max(u)+.2),xticks=u,xlabel='Stage')
            b.set_ylabel('Check NRMSE (%)',color='#215b9b',labelpad=1)
            b.tick_params(axis='y',colors='#215b9b')
            b.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
            c=b.twinx()
            c.plot(u,f,'s--',color='#b84924',ms=4)
            c.set_ylim(0,max(f)*1.15)
            c.yaxis.set_major_locator(MaxNLocator(5))
            c.tick_params(axis='y',colors='#b84924')
            c.set_ylabel(r'$f_{\max}$ ('+d['f_unit']+')',color='#b84924')
    fig.legend(handles=[Line2D([0],[0],marker='o',ls='',color=clr,label='Stage '+str(i+1)) for i,clr in enumerate(colors)],
        loc='lower center',bbox_to_anchor=(.5,.008),ncol=7,frameon=False,fontsize=9,handletextpad=.2)
    fig.savefig(folder/'maps.png',dpi=128,facecolor='white')
    plt.close(fig)

from collect import csvout
import matplotlib.ticker as ticker

def principal(z):
    return np.where(np.abs(z)>0,np.angle(z),np.nan)

def delta(a,b,phase):
    if phase:
        use=(np.abs(a)>0)&(np.abs(b)>0)
        return np.where(use,np.abs(np.angle(a*np.conj(b))),np.nan)
    return np.abs(np.abs(a)-np.abs(b))

def rms(x):
    return float(np.sqrt(np.nanmean(np.square(x))))

def last_check(z,h):
    n=int(z['batch_sizes'][-1])
    k=int(h['checked'])
    assert n==k or (n==2*k and h['method'].startswith('cross spline'))
    i=np.arange(-n,0)
    if n==2*k:
        i=i[1::2]
    assert len(i)==k and np.all(z['stages'][i]==h['stage'])
    pred=z['accelerated_final'][tuple(z['coords'][i].T)]
    obs=z['measured_values'][i]
    score=100*np.linalg.norm(pred-obs)/np.linalg.norm(obs)
    assert abs(score-h['check_nrmse_pct'])<1e-10
    return pred,obs

def components(folder,n,mode):
    panel=[]
    stats=[]
    for m in s.BENCHMARK_MODELS:
        base=folder/ident(n,'complex',m)
        doc=json.loads(base.with_suffix('.json').read_text())
        a=doc['summary']
        h=doc['stages'][-1]
        with np.load(base.with_suffix('.npz'),allow_pickle=False) as z:
            assert ('ground_truth_k10' in z)==(mode==1)
            p=z['accelerated_k10']
            grid=output_grid(z)
            xy=z['coords_xy']
            stages=z['stages']
            cp,co=last_check(z,h)
            target=z['ground_truth_k10'] if mode==1 else z['measured_values']
            assert p.shape==(a['output_ny'],a['output_nx'])
        metric=dict(case=n,model=a['model'],scan_mode=mode,amplitude_unit='V/m' if n>=6 else 'a.u.',
            last_stage=int(h['stage']),check_points=len(cp),check_amplitude_rmse=rms(delta(cp,co,False)),
            check_phase_valid=int(np.isfinite(delta(cp,co,True)).sum()),check_phase_rmse_rad=rms(delta(cp,co,True)))
        if mode==1:
            metric.update(target_points=p.size,target_amplitude_rmse=rms(delta(p,target,False)),
                target_phase_valid=int(np.isfinite(delta(p,target,True)).sum()),target_phase_rmse_rad=rms(delta(p,target,True)))
        panel.append((a,p,target,xy,stages,cp,co,grid))
        stats.append(metric)
    csvout(folder/'complex_components.csv',stats)
    return panel,stats

def cb(ax,im,cyclic=False):
    bar=ax.inset_axes([1.036,.0,.037,1.])
    c=ax.figure.colorbar(im,cax=bar)
    c.outline.set_visible(False)
    if cyclic:
        c.set_ticks([-np.pi,-np.pi/2,0,np.pi/2,np.pi],labels=['−π','−π/2','0','π/2','π'])
    else:
        c.locator=MaxNLocator(nbins=5)
        c.formatter=ticker.ScalarFormatter(useMathText=True)
        c.formatter.set_powerlimits((-2,3))
        c.update_ticks()
    bar.tick_params(labelsize=8,length=2)
    bar.yaxis.get_offset_text().set_fontsize(8)

def series(ax,err,unit,ymax):
    y=np.arange(1,len(err)+1)
    m=rms(err)
    ax.vlines(y,0,err,color='#83b2c4',lw=1.4)
    ax.scatter(y,err,color='#126281',s=15,zorder=3)
    ax.axhline(m,ls='--',lw=1.5,color='#db6535')
    ax.set(ylim=(0,ymax*1.12),xlim=(0,len(err)+1),xticks=[1]+list(range(len(err)//4,len(err)+1,len(err)//4)))
    ax.set_box_aspect(1)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,3),useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(8)
    ax.grid(axis='y',alpha=.20)
    ax.set_xlabel(f'Check index   ·   RMSE {m:.4g} {unit}',fontsize=9)
    ax.tick_params(labelsize=8)

def render_component(folder,n,mode,plots,phase):
    valid=mode==1
    title='Phase' if phase else 'Amplitude'
    unit='rad' if phase else 'V/m' if n>=6 else 'a.u.'
    name=f'complex_{title.lower()}.png'
    project=principal if phase else np.abs
    cm='twilight_shifted' if phase else 'viridis'
    scale=Normalize(-np.pi,np.pi) if phase else Normalize(0,max(float(np.abs(z).max()) for row in plots for z in row[1:3]))
    errors=[delta(p,r,phase) if valid else delta(pc,rc,phase) for a,p,r,xy,st,pc,rc,grid in plots]
    ymax=max(float(np.nanmax(e)) for e in errors) or 1e-16
    ratio=plots[0][-1].display_ratio
    height=4.4+4.5/ratio
    fig,axes=plt.subplots(2,4,figsize=(15,height),gridspec_kw=dict(wspace=.49,hspace=.47))
    fig.subplots_adjust(left=.064,right=.936,top=1-1.87/height,bottom=1.25/height)
    fig.text(.046,1-.46/height,f'Case {n:02d}   /   {s.FUNCTION_NAMES[n]}',weight='bold',fontsize=18)
    tag='Validation' if valid else 'Measurement only'
    fig.text(.046,1-.84/height,f'Complex field   /   {title} ({unit})    ·    {tag}    ·    Joint Scan',color='#116e6b',weight='bold',fontsize=13)
    caption='Reference and reconstruction use the same k = 10 grid.' if valid else 'Checks compare predictions with fresh observations at the final stage. The dashed line marks the check RMSE.'
    measure='Wrapped phase error in radians. Zero amplitudes are excluded.' if phase else f'Amplitude error is the absolute difference of magnitudes ({unit}).'
    fig.text(.046,1-1.16/height,caption+' '+measure,fontsize=10)
    heads=['Sampling by stage','Reference' if valid else 'Observed samples','Joint reconstruction',
           ('Wrapped absolute error' if phase else 'Absolute error') if valid else 'Absolute check error']
    for i,((a,p,r,xy,st,cp,co,grid),e) in enumerate(zip(plots,errors)):
        for j,ax in enumerate(axes[i]):
            if i==0: ax.set_title(heads[j],pad=15)
            if j==3 and not valid:
                series(ax,e,unit,ymax)
                continue
            grid.set_axes(ax,ticks=3)
            ax.set_facecolor('#f0f4f7')
            if j==0:
                for k in np.unique(st):
                    x,y=xy[st==k].T
                    ax.scatter(x,y,color=colors[int(k)-1],s=4.8 if len(st)<3000 else 2.1,alpha=.88,edgecolors='none',clip_on=False)
                ax.set_ylabel(a['model'],weight='bold',labelpad=10,fontsize=11)
                ax.set_xlabel(f"{len(st):,} readings   ·   {a['stages']} stages")
            elif j==1 and not valid:
                im=ax.scatter(*xy.T,c=project(r),s=float(np.clip(17000/len(st),5,33)),cmap=cm,norm=scale,edgecolors='none',clip_on=False)
                cb(ax,im,phase)
                ax.set_xlabel(f'Measured {title.lower()} ({unit})')
            else:
                value=project(r) if j==1 else project(p) if j==2 else e
                im=grid.imshow(ax,value,cmap=cm if j!=3 else 'magma',norm=scale if j!=3 else Normalize(0,ymax))
                grid.set_axes(ax,ticks=3)
                cb(ax,im,phase and j!=3)
                if j==1:
                    ax.set_xlabel(f'Reference {title.lower()} ({unit})')
                elif j==2:
                    ax.set_xlabel(f'{p.shape[1]} × {p.shape[0]}   ·   k = 10   ·   {unit}')
                else:
                    ax.set_xlabel(f'RMSE   {rms(e):.5g} {unit}',weight='bold')
    ns=max(int(t[4].max()) for t in plots)
    fig.legend(handles=[Line2D([0],[0],ls='',marker='o',color=colors[j],label='Stage '+str(j+1)) for j in range(ns)],loc='lower left',bbox_to_anchor=(.039,.023),ncol=ns,frameon=False,handletextpad=.15,columnspacing=1.2)
    fig.text(.944,.042,'Physical coordinates (m)   /   x horizontal, y vertical' if n>=6 else 'Physical coordinates   /   x horizontal, y vertical',ha='right',fontsize=9,color='#496079')
    fig.savefig(folder/name,dpi=136,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    root=Path(sys.argv[1])
    cases=list(map(int,sys.argv[2:])) or list(s.BENCHMARK_IDS)
    all_stats={1:[],2:[]}
    for n in cases:
        for mode in (1,2):
            folder=root/FOLDERS[mode]/f'case_{n:02d}'
            render(root,n,mode)
            data,rows=components(folder,n,mode)
            all_stats[mode].extend(rows)
            for phase in (False,True):
                render_component(folder,n,mode,data,phase)
        print('Charts saved for case',n,flush=True)
    if cases==list(s.BENCHMARK_IDS):
        for mode,rows in all_stats.items():
            csvout(root/FOLDERS[mode]/'complex_components.csv',rows)
