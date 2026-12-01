"""Changing the evaluation objective must not mutate old scores or select on test GT."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_chamfer import metric_proxy, summary
from vggt_budget.protocol import choose_fixed, select_policy


class ObjectiveTests(unittest.TestCase):
    def test_new_objective_reselects_without_overwriting_depth(self):
        rows=[]
        for scene in ['dev_a','dev_b']:
            for seed in [0,1,2]:
                for edge,depth,chamfer in [(224,.1,.8),(518,.2,.3)]:
                    rows.append(dict(scene=scene,seed=seed,id=f'{scene}_{seed}_{edge}',requested_views=4,
                                     views=4,long_edge=edge,status='ok',inference_seconds=.2,
                                     depth={'abs_rel':depth},overall=chamfer))
        before=deepcopy(rows)
        old=choose_fixed(rows,[1.])
        new=choose_fixed(metric_proxy(rows),[1.])
        self.assertEqual(old['1.0']['long_edge'],224)
        self.assertEqual(new['1.0']['long_edge'],518)
        best,status=select_policy(metric_proxy(rows[:6]),0,1.,'oracle',None)
        self.assertEqual(status,'ok')
        self.assertEqual(best['long_edge'],518)
        self.assertEqual(rows,before)

    def test_scene_coverage_excludes_incomplete_seed_sets(self):
        from analyze_chamfer import METRICS
        rows=[]
        for scene,value in [('a',1.),('b',100.)]:
            for seed in [0,1,2]:
                rows.append(dict(grid='expanded',budget_seconds=1.,policy='more_pixels',scene=scene,
                                 seed=seed,status='ok',**{m:value for m in METRICS}))
        rows[-1]['status']='budget_exceeded'
        result=summary(rows,['a','b'])[0]
        self.assertEqual(result['covered_scenes'],1)
        self.assertEqual(result['overall'],1.)


if __name__=='__main__':
    unittest.main()
