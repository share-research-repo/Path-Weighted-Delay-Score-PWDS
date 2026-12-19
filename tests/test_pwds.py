"""Regression tests"""
import tempfile
import zipfile
from pathlib import Path
import unittest
import math
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(ROOT))
import scheduling as s
import displacement as p

class PWDSRegression(unittest.TestCase):
    def test_exact_counts_and_dummy_handling(self):
        # Dummy start 1 -> real 2,3 -> real 4 -> dummy end 5.
        succ = {1:[2,3],2:[4],3:[4],4:[5],5:[]}
        C, B, paths = p.dp(succ, 3)
        E, F, pe, _ = p.enumerate_segments(succ, 3)
        self.assertEqual((C,B,paths),(E,F,pe))
        self.assertEqual(C[2][:3],[1,0,0])
        self.assertEqual(B[2][:3],[1,0,0])
        self.assertEqual(C[4][:3],[1,2,0])
        coeff = np.array([1/(3*math.comb(2,k)) for k in range(3)])
        np.testing.assert_allclose(np.array(C[4][:3])@coeff,2/3)

    def test_real_benchmark(self):
        arc = ROOT / 'data' / 'j30_sm_dataset.zip'
        if not arc.exists():
            self.skipTest('Place the J30 benchmark ZIP in data/.')
        with zipfile.ZipFile(arc) as z, tempfile.TemporaryDirectory() as td:
            members = [x for x in z.namelist() if Path(x).name.lower()=='j3038_9.sm']
            self.assertEqual(len(members),1)
            f=Path(td)/'j3038_9.sm';f.write_bytes(z.read(members[0])); data=s.parse_psplib_sm(f)
            ctx=s.context(data); n, succ, res, cap, demand, dur, src, sink=data
            C,B,paths=p.dp(succ,n-2); E,F,pe,_=p.enumerate_segments(succ,n-2)
            self.assertEqual((C,B,paths),(E,F,pe)); real=list(range(2,sink))
            c=np.array([1/((n-2)*math.comb(n-3,k)) for k in range(n-2)])
            a=np.array([C[j][:n-2] for j in real])@c
            b=np.array([B[j][:n-2] for j in real])@c
            q=np.array([sum(demand[j].values()) for j in real]);w=q*a;wl=q*(a+b)
            expected=pd.read_csv(ROOT/'tests/expected_J3038_9_weights.csv')
            for tag, factor, weight in [('dummy_free',a,w),('legacy',a+b,wl)]:
                ref=expected[expected.Variant==tag].sort_values('Activity')
                np.testing.assert_allclose(factor,ref.PathFactor,rtol=0,atol=1e-13)
                np.testing.assert_allclose(weight,ref.PathWeight,rtol=0,atol=1e-12)
            expected=pd.read_csv(ROOT/'tests/expected_J3038_9.csv').set_index(['Scheme','Rule'])
            self.assertEqual(len(expected),78)
            import hashlib
            for scheme in ('SSGS','PSGS'):
                for rule in s.RULE_IDS:
                    st,fn,m,seq=s.schedule(data,ctx,rule,scheme);s.verify_schedule(data,st,fn,m)
                    d=np.array([st[j]-ctx['est'][j] for j in real]); row=expected.loc[(scheme,rule)]
                    self.assertEqual(m,row.Makespan)
                    self.assertEqual(ctx['eft'][sink],row.CPM)
                    self.assertEqual(hashlib.sha256(','.join(str(st[j]) for j in ctx['jobs']).encode()).hexdigest(),row.ScheduleID)
                    np.testing.assert_allclose([d@w/w.sum(),d@wl/wl.sum(),d@q/q.sum(),d.mean()],row[['PWDS_dummy_free','PWDS_legacy','WDS_RD','WDS_uniform']].to_numpy(float),rtol=0,atol=1e-10)
            # The short public example must also reproduce all comparator scores,
            # decomposition, relative scores, and contribution statistics.
            ref = pd.read_csv(ROOT / 'tests/expected_J3038_9_displacement.csv').set_index(['Scheme','Rule'])
            mapping = {'WDS':'WDS','propagated':'Prop','local':'Local','RWDS_percent':'Relative',
                       'max_contribution':'MaxContribution','critical_share':'CriticalShare','top10_share':'Top10Share'}
            for scheme, rule in ref.index:
                result = p.evaluate_example(f, rule, scheme)
                self.assertEqual(result['makespan'], ref.loc[(scheme,rule),'Makespan'])
                for name, scores in result['scores'].items():
                    for field, col in mapping.items():
                        actual = scores[field] if scores[field] is not None else np.nan
                        np.testing.assert_allclose(actual, ref.loc[(scheme,rule),f'{col}_{name}'],
                                                   rtol=0,atol=1e-10,equal_nan=True)


if __name__ == '__main__': unittest.main(verbosity=2)
