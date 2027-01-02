"""Replay two versions on three blind inputs and plot the common-grid error magnitude."""
import os,sys
from pathlib import Path
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from builtin import app,prev,field_error
from holdout import fields as holdout_fields, sim

def one(m,field,kind,level,rule):
    sim.M=m
    grid=m.ScanGrid((sim.B,sim.B),regression_scaling='isotropic')
    noise=sim.noise(field,kind,grid.shape)
    rms=sim.rms_calibration(field,grid.x)
    old=m._joint_sample
    def run(*args,**kwargs):
        return old(*args,**kwargs,joint_stopping=rule,adaptive_stage3_grid=(rule=='stagewise'),signal_mode='legacy')
    with patch.object(m,'_joint_sample',run):
        row,_,fit,rc,values=sim.blind(field,kind,1,level,grid,noise,rms)
    clean=sim.signal(field,kind,grid.x[None,:],grid.y[:,None])
    f=m.estimate_ground_truth_f_max(clean,1.,1.,.99)
    target=m.uniform_grid_stats(f,row['measured'],1.,1.,10)
    t=grid.output_grid((target['ny'],target['nx']))
    truth=sim.signal(field,kind,t.x[None,:],t.y[:,None])
    pred=fit(t.shape)
    image=100*abs(pred-truth)/np.sqrt(np.mean(abs(truth)**2))
    return row, image, field_error(pred,truth)

def main():
    ex=[('H049','real','50','low_noise_only'),('H042','real','clean','stagewise'),('H018','complex','clean','low_noise_only')]
    fields={p['field_id']:p for p in holdout_fields()}
    fig,axs=plt.subplots(2,3,figsize=(12.2,8.35))
    fig.subplots_adjust(top=.82,bottom=.09,left=.085,right=.86,wspace=.16,hspace=.26)
    fig.text(.037,.948,'Boundary error in three high-order spline reconstructions',fontsize=17,weight='bold',color='#172e42')
    fig.text(.037,.896,'Multi-KNN   /   k = 10   /   Pointwise absolute error as a percentage of the RMS reference signal',fontsize=11.5,color='#455e72')
    data=[]
    for j,(tag,kind,level,rule) in enumerate(ex):
        for i,(version,m,lab) in enumerate([('before',prev,'31ad56b'),('checked',app,'Updated')]):
            tab=pd.read_csv(Path(version)/'holdout'/'extreme_checks.csv')
            row,arr,e=one(m,fields[tag],kind,level,rule)
            ref=tab[(tab.run_id==row['run_id'])&(tab.policy==('paper' if rule=='stagewise' else 'default'))]
            assert len(ref)==3 and (ref.route==row['route_sha256']).all()
            assert np.allclose(e,ref.E10_ref,rtol=1e-7,atol=1e-9)
            name='old' if i==0 else 'new'
            data.append(dict(run_id=row['run_id'],policy=rule,version=name,method=row['method'],M=row['measured'],
                             common_side=arr.shape[0],max_point_percent=arr.max(),NRMSE10=e))
            a=axs[i,j]
            img=a.imshow(np.clip(arr,1.e-3,1.e6),cmap='inferno',norm=LogNorm(1.e-3,1.e6),
                         interpolation='nearest',origin='lower',extent=(0,1,0,1))
            if not i:
                a.set_title(f"{tag}   ·   {kind}   ·   "+('clean' if level=='clean' else level+' dB'),
                            weight='bold',fontsize=11.5,pad=10,color='#172e42')
            if not j:a.set_ylabel(lab,weight='bold',fontsize=13,labelpad=8,color='#172e42')
            a.set_xlabel('Degree '+str(int(ref.degree.iloc[0]))+f'    /    NRMSE {e:,.3f}%',fontsize=11,labelpad=6,color='#172e42')
            a.set_xticks([]);a.set_yticks([])
            for spine in a.spines.values():spine.set_visible(False)
    bar=fig.colorbar(img,cax=fig.add_axes([.889,.127,.017,.655]),ticks=[10.**i for i in range(-3,7)])
    bar.ax.set_title('Error (%)',pad=12,fontsize=10)
    bar.ax.tick_params(labelsize=10)
    bar.outline.set_visible(False)
    dest=Path('out/synthetic')
    dest.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(data).to_csv(dest/'edge_maps.csv',index=False)
    fig.savefig('out/edge_maps.png',dpi=140,facecolor='white')
    plt.close(fig)
if __name__=='__main__':main()
