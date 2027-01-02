"""Regression checks on measured profiles, independent checks, spline edges and the notebook."""
import ast
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

base=Path(os.environ['SCAN_SRC'])
sys.path.insert(0,str(base))
import scan_7stage_retrain as m


class StabilityTests(unittest.TestCase):
    def test_notebook(self):
        import nbformat
        nb=nbformat.read(base/'scan_7stage_retrain.ipynb',as_version=4)
        nbformat.validate(nb)
        def functions(s):
            return {f.name:ast.dump(f) for f in ast.parse(s).body if isinstance(f,ast.FunctionDef)}
        script=functions((base/'scan_7stage_retrain.py').read_text())
        nbc={}
        for cell in nb.cells:
            if cell.cell_type=='code':
                nbc.update(functions(cell.source))
        for name in ('_edge_test_axis','_surface','_select_cross_spline','_smoothing_width',
                     '_profile_detail','_residual_spike','_smoothing_grid','_continuous_profile_test',
                     '_smooth_surface','_joint_sample'):
            self.assertEqual(script[name],nbc[name],name)
        self.assertEqual(m.JOINT_STOPPING,'low_noise_only')
        self.assertFalse(m.ADAPTIVE_STAGE3_GRID)

    @staticmethod
    def profile(n,f,complex_data=True):
        k=max(33,2*int(np.ceil(n/20))+1)
        u=m._nodes(n,k)/(n-1)
        rng=np.random.default_rng(5)
        y=np.exp(2j*np.pi*f*u)+.008*(rng.standard_normal(k)+1j*rng.standard_normal(k))
        return y if complex_data else y.real

    def test_dense_signal_or_noise(self):
        for side in (321,563,1001):
            g=m.ScanGrid((side,side))
            for c in (False,True):
                low=self.profile(side,2.,c)
                mid=self.profile(side,7.5,c)
                high=self.profile(side,12.,c)
                for a in (.0001,1.,1.e3):
                    self.assertEqual(m._smoothing_grid(g,[a*low,a*low],(33,33)),(33,33))
                    self.assertEqual(m._smoothing_grid(g,[a*low,a*mid],(33,33)),(33,41))
                    self.assertIsNone(m._smoothing_grid(g,[a*high,a*low],(33,33)))

    def test_rectangular(self):
        for shape in [(321,563),(563,321)]:
            g=m.ScanGrid(shape)
            p=[self.profile(n,f) for n,f in zip(shape,(7.5,2.))]
            self.assertEqual(m._smoothing_grid(g,p,(33,33)),(41,33))
        g=m.ScanGrid((400,600),x_range=(0.,1.5))
        p=[self.profile(n,2.) for n in g.shape]
        self.assertEqual(m._smoothing_grid(g,p,g.stage_shape(33)),(33,49))

    def test_power_resolution(self):
        for dtype in (float, complex):
            for n in (192,384):
                obs = np.ones(n, dtype)
                self.assertIsNone(m._density_noise_floor(.01,0.,648,obs))
                self.assertLess(m._density_noise_floor(.01,1.,648,obs),.01)
                self.assertGreater(m._density_noise_floor(.03162,1.,648,obs),.01)
                self.assertAlmostEqual(m._density_noise_floor(.02,4.,648,obs),
                                       m._density_noise_floor(.01,1.,648,obs))
    def test_spike(self):
        rng=np.random.default_rng(117)
        for c in (False,True):
            x=rng.standard_normal(384)
            if c:x=x+1j*rng.standard_normal(384)
            self.assertFalse(m._residual_spike(x,x.size))
            x[1]+=25
            self.assertTrue(m._residual_spike(x,x.size))
            self.assertTrue(m._residual_spike(x*1.e-5,x.size))

    def test_power_and_complex_edges(self):
        for power in (True,False):
            a=[np.linspace(0,1,30),np.linspace(0,1,27)]
            y,x=np.meshgrid(*a,indexing='ij')
            v=1.+.3*x+.5*y
            if not power:v=v+1j*y
            candidates=[(i,k,m._surface(a,v,k,power),power) for i,k in enumerate([17,5,3])]
            choice,rejected=m._select_cross_spline(candidates,a,2.)
            self.assertEqual((choice[1],rejected),(17,()))
            v[2,2]+=.01
            candidates=[(i,k,m._surface(a,v,k,power),power) for i,k in enumerate([17,5,3])]
            choice,rejected=m._select_cross_spline(candidates,a,2.)
            self.assertEqual((choice[1],rejected),(5,(17,)))

    def test_subpeak_and_nonfinite(self):
        axes=[np.linspace(0,1,27)]*2
        def stable(query_axes):return np.ones(tuple(map(len,query_axes)))
        def oscillating(query_axes):
            z=stable(query_axes); z[2,2]=1.2;return z
        def failed(query_axes):return np.nan*stable(query_axes)
        choice,rejected=m._select_cross_spline(
            [(0.,17,failed,False),(.01,13,oscillating,False),(.02,3,stable,False)],axes,1.)
        self.assertEqual((choice[1],rejected),(3,(17,13)))

    def test_dense_noise_without_reference(self):
        for side in (320,321,563):
            g=m.ScanGrid((side,side))
            read,_=m.make_reader(g,9,'complex',settings=m.antenna_settings())
            field=read(*np.meshgrid(g.x,g.y))
            rng=np.random.default_rng(202691)
            field+=.01*np.sqrt(np.mean(abs(field)**2)/2)*(rng.normal(size=g.shape)+1j*rng.normal(size=g.shape))
            def acquire(stage,rc):return field[tuple(rc.T)]
            def run(rule='continuous_noise',smoothing='qr',checks=2048):
                with patch.object(m,'estimate_ground_truth_f_max',side_effect=AssertionError('reference access')):
                    scan=m._joint_sample(g,'complex',acquire,2,4,m.RBF_MEMBERS,.99,1,'all',None,None,checks,
                                         joint_stopping=rule,adaptive_stage3_grid=True,signal_mode='legacy',
                                         detail_analysis=False,smoothing=smoothing)
                self.assertEqual(len(np.unique(scan['coords'],axis=0)),scan['n_measured'])
                self.assertLessEqual(scan['n_measured'],scan['budget'])
                return scan
            s=run()
            self.assertEqual(s['smoothing'],'qr')
            self.assertEqual(s['stop_reason'],'noise confirmed')
            self.assertEqual(bool(s['history'][-1].get('density_check')),side>320)
            if side==563:
                for backend in ('svd','direct_svd'):
                    other=run(smoothing=backend)
                    self.assertTrue(np.isfinite(other['joint_surface']((42,63))).all())
                for checks in [120,192]:
                    self.assertIsNone(run(checks=checks)['smoothing'])
                with patch.object(m,'_borderline_noise_test',return_value=True):
                    s=run()
                    self.assertEqual(s['history'][-1]['pooled_checks'],384)
                    self.assertEqual(s['stop_reason'],'noise check failed')
                    self.assertFalse(s['history'][-1]['density_pass'])
                with patch.object(m,'_residual_spike',side_effect=lambda r,*args,**kw: r.ndim==2):
                    s=run()
                    self.assertTrue(s['history'][-1]['fit_spike'])
                    self.assertEqual(s['stop_reason'],'noise check failed')
                with patch.object(m,'_residual_spike',side_effect=lambda r,*args,**kw: r.size==192):
                    s=run()
                    self.assertTrue(s['history'][-1]['check_spike'])
                    self.assertEqual(s['stop_reason'],'noise check failed')
if __name__=='__main__':
    unittest.main(verbosity=2)
