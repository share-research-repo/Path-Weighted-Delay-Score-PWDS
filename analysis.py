"""Schedule-ranking and pair comparisons, worked examples, grouped retrospective regression,
project-cluster bootstrap, paired sign-flip tests and Holm adjustment."""

import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import argparse, hashlib, json, time, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import Parallel, delayed
SEED = 20261214
BOOT = 2000
PERM = 10000
W = ['RD', 'NET', 'PWDS', 'RWC', 'CNRD', 'TF', 'RN', 'PCN', 'Legacy']
KEY = ['Dataset', 'Instance', 'Scheme', 'Rule']
G = KEY[:2]
BASE = ['N_activities', 'NetworkComplexity_arcs_per_node', 'ResourceFactor_observed', 'RS_mean']
RS = ['ResourceStrengthObserved_R' + str(i) for i in range(1, 5)]
S = {'B1': BASE, 'B2': BASE + ['DispMean'], 'B3': BASE + ['DispMean', 'DispSD', 'DispMax']}
for w in W:
    S['B3+' + w] = S['B3'] + ['WDS_' + w]
S['B3+CPMratio'] = S['B3'] + ['RD_CPM_percent']
for w in ['PWDS', 'RD', 'NET']:
    S['B3+CPMratio+' + w] = S['B3+CPMratio'] + ['WDS_' + w]
INT = ['B3+UNI+int'] + ['B3+' + w + '+int' for w in W]
RIDGE = dict(alpha=1.0, solver='cholesky')
HGB = dict(max_iter=60, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0, early_stopping=False, random_state=SEED)

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def load(path):
    """Read the analysis dataset and assign fixed, project-grouped folds."""
    d = pd.read_csv(path, usecols=KEY + ['InstanceGroup', 'ScheduleID', 'Makespan', 'CPM', 'ReferenceMakespan', 'RD_percent', 'RD_CPM_percent', 'DispMean', 'DispSD', 'DispMax', 'WDS_UNI'] + BASE[:-1] + RS + ['WDS_' + w for w in W])
    assert len(d) == 112320 and (not d.duplicated(KEY).any()) and d.groupby(G + ['Scheme']).size().eq(39).all()
    d['RS_mean'] = d[RS].mean(axis=1)
    assert d.RS_mean.notna().all()
    assert np.allclose(d.DispMean, d.WDS_UNI, atol=1e-10)
    assert np.allclose(d.RD_percent, 100 * (d.Makespan / d.ReferenceMakespan - 1), atol=1e-10)
    assert np.allclose(d.RD_CPM_percent, 100 * (d.Makespan / d.CPM - 1), atol=1e-10)
    d = d.sort_values(KEY).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    folds = {}
    for ds, g in d.groupby('Dataset'):
        u = np.sort(g.InstanceGroup.unique())
        assert len(u) == 480
        rng.shuffle(u)
        folds.update({x: i % 5 for i, x in enumerate(u)})
    d['Fold'] = d.InstanceGroup.map(folds)
    assert d.groupby(['Dataset', 'Fold']).InstanceGroup.nunique().eq(96).all()
    return d

def met(y, p):
    return [mean_absolute_error(y, p), mean_squared_error(y, p) ** 0.5, r2_score(y, p)]

def fit(d, f, out):
    """Fit the specified model comparisons on one training fold and save held-out results."""
    te = d.Fold.eq(f).to_numpy()
    y = d.RD_percent.to_numpy()
    eq = ~(d.Rule.isin(['LPF', 'DRC']) | (d.Scheme == 'SSGS') & (d.Rule == 'DRS')).to_numpy()
    pred = {}
    rows = []
    for scope, mask in [('all', np.ones(len(d), bool)), ('reduced', eq)]:
        tr = ~te & mask
        ts = te & mask
        a = d.loc[tr]
        b = d.loc[ts]
        enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        ct = enc.fit_transform(a[['Rule', 'Scheme']])
        ce = enc.transform(b[['Rule', 'Scheme']])
        oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        ot = oe.fit_transform(a[['Rule', 'Scheme']])
        oz = oe.transform(b[['Rule', 'Scheme']])
        sgt = (a.Scheme == 'PSGS').to_numpy(float)
        sge = (b.Scheme == 'PSGS').to_numpy(float)
        for model in ['Ridge', 'HistGBT']:
            specs = list(S) + (INT if model == 'Ridge' else []) if scope == 'all' else ['B3', 'B3+PWDS', 'B3+RD', 'B3+NET']
            for spec in specs:
                t = time.perf_counter()
                c = f'{scope}__{model}__{spec}'
                checkpoint = out / f'fit_{f}_{c}.npz'
                if checkpoint.exists():
                    q = np.load(checkpoint)
                    v = q['pred']
                    ma, rm, r2, sec = q['stats']
                    pred[c] = v
                    rows.append(dict(Scope=scope, Model=model, Spec=spec, Fold=f, TrainRows=tr.sum(), TestRows=ts.sum(), MAE=ma, RMSE=rm, R2=r2, Seconds=sec))
                    continue
                inter = spec.endswith('+int')
                cols = BASE + ['DispSD', 'DispMax', 'DispMean'] if spec == 'B3+UNI+int' else S[spec[:-4] if inter else spec]
                x = a[cols].to_numpy()
                z = b[cols].to_numpy()
                assert np.isfinite(x).all() and np.isfinite(z).all()
                if model == 'Ridge':
                    sc = StandardScaler()
                    x = sc.fit_transform(x)
                    z = sc.transform(z)
                if inter:
                    x = np.column_stack([x, x[:, -1, None] * x[:, :4], x[:, -1] * sgt])
                    z = np.column_stack([z, z[:, -1, None] * z[:, :4], z[:, -1] * sge])
                x = np.column_stack([x, ct if model == 'Ridge' else ot])
                z = np.column_stack([z, ce if model == 'Ridge' else oz])
                m = Ridge(**RIDGE) if model == 'Ridge' else HistGradientBoostingRegressor(**HGB, categorical_features=[x.shape[1] - 2, x.shape[1] - 1])
                m.fit(x, y[tr])
                p = m.predict(z)
                assert np.isfinite(p).all()
                c = f'{scope}__{model}__{spec}'
                v = np.full(te.sum(), np.nan)
                v[mask[te]] = p
                pred[c] = v
                ma, rm, r2 = met(y[ts], p)
                sec = time.perf_counter() - t
                np.savez_compressed(checkpoint, pred=v, stats=[ma, rm, r2, sec])
                rows.append(dict(Scope=scope, Model=model, Spec=spec, Fold=f, TrainRows=tr.sum(), TestRows=ts.sum(), MAE=ma, RMSE=rm, R2=r2, Seconds=sec))
                print(f, f'{c}: {ma:.4f}', flush=True)
    pd.DataFrame({'Row': np.flatnonzero(te), **pred}).to_csv(out / f'fold_{f}_predictions.csv.gz', index=False)
    pd.DataFrame(rows).to_csv(out / f'fold_{f}_metrics.csv', index=False)

def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    r = np.empty(len(p))
    r[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return r

def summarize(d, out):
    """Aggregate held-out metrics, project-cluster uncertainty and paired comparisons."""
    fm = pd.concat([pd.read_csv(out / f'fold_{f}_metrics.csv') for f in range(5)], ignore_index=True)
    fm.to_csv(out / 'fold_metrics.csv', index=False)
    pred = pd.concat([pd.read_csv(out / f'fold_{f}_predictions.csv.gz') for f in range(5)]).sort_values('Row').reset_index(drop=True)
    assert np.array_equal(pred.Row, np.arange(len(d)))
    cols = list(pred.columns[1:])
    y = d.RD_percent.to_numpy()
    groups, idx = np.unique(d.InstanceGroup, return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(SEED)
    ds = np.array([x.split(':')[0] for x in groups])
    B = np.zeros((BOOT, n))
    for name in np.unique(ds):
        ii = np.flatnonzero(ds == name)
        B[:, ii] = rng.multinomial(len(ii), np.repeat(1 / len(ii), len(ii)), size=BOOT)
    signs = rng.choice([-1.0, 1.0], size=(PERM, n))
    tot = {}
    bm = {}
    summ = []
    ranks = []
    rdiag = []
    errs = []
    distinct = ~d.duplicated(G + ['Scheme', 'ScheduleID']).to_numpy()
    gs = list(d.groupby(G + ['Scheme'], sort=False).indices.items())
    dsens = []
    for c in cols:
        scope, model, spec = c.split('__')
        p = pred[c].to_numpy()
        mask = np.isfinite(p)
        e = y[mask] - p[mask]
        ix = idx[mask]
        cnt, ae, se, ys, ys2 = [np.bincount(ix, weights=v, minlength=n) for v in [np.ones(len(ix)), abs(e), e * e, y[mask], y[mask] ** 2]]
        tot[c] = (cnt, ae, se, ys, ys2)
        bn = B @ cnt
        bs = B @ se
        bm[c] = np.column_stack([B @ ae / bn, np.sqrt(bs / bn), 1 - bs / (B @ ys2 - (B @ ys) ** 2 / bn)])
        h = fm[(fm.Scope == scope) & (fm.Model == model) & (fm.Spec == spec)]
        rec = dict(Scope=scope, Model=model, Spec=spec, Rows=int(mask.sum()))
        for f in range(5):
            q = mask & d.Fold.eq(f).to_numpy()
            assert np.allclose(met(y[q], p[q]), h[h.Fold == f][['MAE', 'RMSE', 'R2']].iloc[0], atol=1e-10)
        for j, m in enumerate(['MAE', 'RMSE', 'R2']):
            rec.update({'OOF_' + m: met(y[mask], p[mask])[j], m + '_mean': h[m].mean(), m + '_sd': h[m].std(ddof=1), m + '_CI_low': np.quantile(bm[c][:, j], 0.025), m + '_CI_high': np.quantile(bm[c][:, j], 0.975)})
        summ.append(rec)
        errs.append(pd.DataFrame(dict(InstanceGroup=groups, Scope=scope, Model=model, Spec=spec, Rows=cnt, AbsErrorSum=ae, SquaredErrorSum=se, TargetSum=ys, TargetSquaredSum=ys2)))
        for ev, em in [('configurations', mask)] + ([('distinct_schedules', mask & distinct)] if scope == 'all' else []):
            yy = y.reshape(-1, 39)
            pp = p.reshape(-1, 39)
            mm = em.reshape(-1, 39)
            assert mm.any(axis=1).all()
            aa = np.where(mm, yy, np.nan)
            bb = np.where(mm, pp, np.nan)
            ar = rankdata(np.round(aa, 10), axis=1, nan_policy='omit')
            br = rankdata(np.round(bb, 10), axis=1, nan_policy='omit')
            ar -= np.nanmean(ar, axis=1, keepdims=True)
            br -= np.nanmean(br, axis=1, keepdims=True)
            den = np.sqrt(np.nansum(ar * ar, axis=1) * np.nansum(br * br, axis=1))
            rho = np.divide(np.nansum(ar * br, axis=1), den, out=np.full(len(den), np.nan), where=den > 0)
            amin = np.nanmin(aa, axis=1)
            bmin = np.nanmin(bb, axis=1)
            ba = mm & np.isclose(yy, amin[:, None], rtol=0, atol=1e-10)
            bp = mm & np.isclose(pp, bmin[:, None], rtol=0, atol=1e-10)
            reg = np.sum(np.where(bp, yy, 0), axis=1) / bp.sum(axis=1) - amin
            st = d.iloc[::39][G + ['Scheme']].reset_index(drop=True).assign(Rho=rho, ExactBestSet=np.all(ba == bp, axis=1).astype(int), AnyOptimalInPredictedSet=np.any(ba & bp, axis=1).astype(int), Regret_RD_pp=reg, Scope=scope, Model=model, Spec=spec, Evaluation=ev)
            rdiag.append(st)
            for (dataset, sg), g in list(st.groupby(['Dataset', 'Scheme'])) + [(('All', 'All'), st)]:
                ranks.append(dict(Scope=scope, Model=model, Spec=spec, Evaluation=ev, Dataset=dataset, Scheme=sg, Groups=len(g), DefinedRho=g.Rho.notna().sum(), MedianRho=g.Rho.median(), MeanRho=g.Rho.mean(), ExactBestSet=g.ExactBestSet.mean(), AnyOptimalInPredictedSet=g.AnyOptimalInPredictedSet.mean(), MeanRegret_RD_pp=g.Regret_RD_pp.mean()))
        if scope == 'all':
            q = mask & distinct
            ma, rm, r2 = met(y[q], p[q])
            dsens.append(dict(Model=model, Spec=spec, Rows=q.sum(), MAE=ma, RMSE=rm, R2=r2))
        print('Summary', c, flush=True)
    pd.DataFrame(summ).to_csv(out / 'model_summary.csv', index=False)
    pd.DataFrame(ranks).to_csv(out / 'ranking_summary.csv', index=False)
    pd.concat(rdiag).to_csv(out / 'ranking_diagnostics.csv.gz', index=False)
    pd.concat(errs).to_csv(out / 'project_error_aggregates.csv.gz', index=False)
    pd.DataFrame(dsens).to_csv(out / 'distinct_schedule_error_sensitivity.csv', index=False)
    comparisons = []
    for scope in ['all', 'reduced']:
        for model in ['Ridge', 'HistGBT']:
            pre = f'{scope}__{model}__'
            pairs = []
            if scope == 'all':
                pairs = [('B2', 'B1', 'baseline'), ('B3', 'B2', 'baseline')] + [('B3+' + w, 'B3', 'weight_vs_B3') for w in W] + [('B3+PWDS', 'B3+' + w, 'PWDS_vs_alternative') for w in W if w != 'PWDS'] + [('B3+CPMratio', 'B3', 'CPM_sensitivity')] + [('B3+CPMratio+' + w, 'B3+CPMratio', 'CPM_sensitivity') for w in ['PWDS', 'RD', 'NET']]
                if model == 'Ridge':
                    pairs += [(s, 'B3' if s == 'B3+UNI+int' else s[:-4], 'interactions') for s in INT] + [('B3+PWDS+int', 'B3+' + w + '+int', 'PWDS_interaction_vs_alternative') for w in ['UNI'] + W if w != 'PWDS'] + [(s, 'B3+UNI+int', 'weight_interaction_vs_unweighted') for s in INT if s != 'B3+UNI+int']
            else:
                pairs = [('B3+' + w, 'B3', 'reduced_weight_vs_B3') for w in ['PWDS', 'RD', 'NET']] + [('B3+PWDS', 'B3+' + w, 'reduced_PWDS_vs_alternative') for w in ['RD', 'NET']]
            for cand, ref, family in pairs:
                ca, rr = (pre + cand, pre + ref)
                t, u = (tot[ca], tot[rr])
                assert np.array_equal(t[0], u[0])
                delta = (u[1] - t[1]) / t[0]
                gain = (bm[rr] - bm[ca]) * np.array([1, 1, -1])
                point = [(u[1].sum() - t[1].sum()) / t[0].sum(), np.sqrt(u[2].sum() / t[0].sum()) - np.sqrt(t[2].sum() / t[0].sum()), (u[2].sum() - t[2].sum()) / (t[4].sum() - t[3].sum() ** 2 / t[0].sum())]
                pval = (1 + np.sum(abs(signs @ delta / n) >= abs(delta.mean()) - 1e-14)) / (PERM + 1)
                rec = dict(Scope=scope, Model=model, Family=family, Candidate=cand, Reference=ref, P_signflip_MAE=pval)
                for j, m in enumerate(['MAE', 'RMSE', 'R2']):
                    rec.update({m + '_gain': point[j], m + '_CI_low': np.quantile(gain[:, j], 0.025), m + '_CI_high': np.quantile(gain[:, j], 0.975)})
                comparisons.append(rec)
    cp = pd.DataFrame(comparisons)
    cp['P_Holm_MAE'] = cp.groupby(['Scope', 'Model', 'Family']).P_signflip_MAE.transform(holm)
    cp.to_csv(out / 'paired_comparisons.csv', index=False)
    pd.concat([d[KEY + ['InstanceGroup', 'ScheduleID', 'Fold', 'RD_percent']], pred.drop(columns='Row')], axis=1).to_csv(out / 'out_of_fold_predictions.csv.gz', index=False)

def fit_models(master, out, jobs=4, folds=tuple(range(5)), fit_only=False):
    """Retrospective Ridge and histogram gradient boosting with grouped folds."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    master_hash = sha(master)
    lock = out / 'input_hash.txt'
    if lock.exists() and lock.read_text().strip() != master_hash:
        raise ValueError('Regression checkpoints belong to a different dataset; use a fresh output folder.')
    if not lock.exists() and list(out.glob('fit_*.npz')):
        raise ValueError('Regression checkpoints lack an input checksum; use a fresh output folder.')
    lock.write_text(master_hash)
    d = load(master)
    d[G + ['InstanceGroup', 'Fold']].drop_duplicates().to_csv(out / 'fold_assignments.csv', index=False)
    Parallel(n_jobs=jobs, backend='loky')((delayed(fit)(d, f, out) for f in folds))
    if not fit_only:
        summarize(d, out)
        meta = dict(status='completed', master_sha256=sha(master), rows=len(d), instances=d.InstanceGroup.nunique(), folds=5, seed=SEED, bootstrap_replicates=BOOT, signflip_replicates=PERM, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, ridge=RIDGE, histgbt=HGB, specifications=S, interactions=INT)
        (out / 'manifest.json').write_text(json.dumps(meta, indent=2))

def compare_schedules(results, examples_only=False):
    """Within-instance ranks, equal/near-makespan pairs, bootstrap and worked examples."""
    from pathlib import Path
    import numpy as np, pandas as pd, hashlib, json, zipfile, gzip
    from scipy.stats import rankdata
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    R = Path(results)
    O = R / 'ranking'
    O.mkdir(exist_ok=True)
    G = ['Dataset', 'Instance', 'Scheme']
    S = ['Dataset', 'Scheme']
    K = G + ['Rule']
    W = ['UNI', 'RD', 'NET', 'PWDS', 'RWC', 'CNRD', 'TF', 'RN', 'PCN', 'Legacy']
    C = ['WDS_' + w for w in W]
    T = 1e-10
    B = 2000
    src = R / 'displacement/master_schedule_dataset.csv.gz'
    arc = R / 'schedules.zip'
    wp = R / 'weights/alternative_activity_weights.csv.gz'

    def sha(p):
        return hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()
    meta = json.loads((R / 'displacement/manifest.json').read_text())
    assert sha(arc) == meta['source_archive_sha256'] and sha(wp) == meta['source_weights_sha256']
    d = pd.read_csv(src, usecols=K + C + ['Makespan', 'RD_percent', 'ReferenceMakespan', 'ScheduleID', 'Local_PWDS', 'Prop_PWDS', 'Top10Share_PWDS', 'CriticalShare_PWDS']).sort_values(K)
    assert len(d) == 112320 and (not d.duplicated(K).any()) and d.groupby(G).size().eq(39).all()
    assert np.allclose(d.RD_percent, 100 * (d.Makespan - d.ReferenceMakespan) / d.ReferenceMakespan, atol=T, rtol=0)

    def ranks(x):
        return rankdata(np.round(x, 10), axis=0)

    def rho(a, b):
        a = a - a.mean()
        b = b - b.mean(axis=0)
        den = np.linalg.norm(a) * np.linalg.norm(b, axis=0)
        return np.divide(a @ b, den, out=np.full(b.shape[1], np.nan), where=den > 0)

    def q(x, p):
        x = np.asarray(x)
        x = x[np.isfinite(x)]
        return np.quantile(x, p) if len(x) else np.nan

    def save(x, name):
        x.to_csv(O / name, index=False)
    import sys
    if examples_only:
        sel = pd.read_csv(O / 'worked_example_selection.csv')
        rs = pd.read_csv(O / 'mean_rule_ranks.csv')
    else:
        rows = []
        rr = []
        pairs = []
        bins = []
        ex = []
        for key, g in d.groupby(G):
            m = g.Makespan.to_numpy()
            x = g[C].to_numpy()
            rd = g.RD_percent.to_numpy()
            rl = g.Rule.to_numpy()
            sig = g.ScheduleID.to_numpy()
            for a, b in [('LST', 'LPF'), ('TRD', 'DRC')] + ([('TRS', 'DRS')] if key[2] == 'SSGS' else []):
                assert sig[rl == a][0] == sig[rl == b][0]
            for mode, keep in [('all_rules', np.ones(len(g), bool)), ('drop_equivalent', ~np.isin(rl, ['LPF', 'DRC'] + (['DRS'] if key[2] == 'SSGS' else []))), ('unique_schedules', ~g.ScheduleID.duplicated().to_numpy())]:
                v = x[keep]
                ms = m[keep]
                r = ranks(ms)
                wr = ranks(v)
                bm = ms == ms.min()
                rds = rd[keep]
                rc = rho(r, wr)
                for k, w in enumerate(W):
                    a = v[:, k]
                    bw = abs(a - a.min()) <= T
                    diff = wr[:, k] - r
                    inter = bm & bw
                    rows.append((*key, mode, w, len(a), rc[k], int(np.ptp(ms) == 0), int(np.ptp(a) <= T), int(not np.array_equal(bm, bw)), int(not inter.any()), inter.sum() / (bm | bw).sum(), np.abs(diff).mean(), rds[bw].min() - rds.min(), rds[bw].mean() - rds.min(), a[bm].min() - a.min(), a[bm].mean() - a.min()))
                    if mode == 'all_rules':
                        rr.extend(((*key, w, rule, b, c, c - b) for rule, b, c in zip(rl, r, wr[:, k])))
            u = g.drop_duplicates('ScheduleID')
            um = u.Makespan.to_numpy()
            ux = u[C].to_numpy()
            ur = ranks(ux)
            i, j = np.triu_indices(len(u), 1)
            dm = abs(um[i] - um[j])
            rel = dm / np.minimum(um[i], um[j])
            for cls, mask in [('exact', dm == 0), ('near_1pct_nonexact', (dm > 0) & (rel <= 0.01 + 1e-12)), ('near_2pct_nonexact', (dm > 0) & (rel <= 0.02 + 1e-12))]:
                a, b = (i[mask], j[mask])
                delta = abs(ux[a] - ux[b])
                gap = abs(ur[a] - ur[b])
                n = len(a)
                for k, w in enumerate(W):
                    v = delta[:, k]
                    h = gap[:, k]
                    pairs.append((*key, cls, w, n, int((v > T).sum()), v.mean() if n else np.nan, np.median(v) if n else np.nan, v.max() if n else np.nan, np.median(h) if n else np.nan, h.max() if n else np.nan))
            for mk, h in u.groupby('Makespan'):
                if len(h) < 2:
                    continue
                v = h.WDS_PWDS.to_numpy()
                spread = v.max() - v.min()
                bins.append((*key, mk, int(mk == m.min()), len(h), spread, h.WDS_UNI.max() - h.WDS_UNI.min(), h.WDS_RD.max() - h.WDS_RD.min()))
                if mk == m.min() and spread > T:
                    ex.append((*key, mk, spread, h.iloc[v.argmin()].Rule, h.iloc[v.argmax()].Rule))
        gr = pd.DataFrame(rows, columns=G + ['Mode', 'Weight', 'N', 'Rho', 'ConstantMakespan', 'ConstantScore', 'BestSetChanged', 'BestSetsDisjoint', 'Jaccard', 'MeanAbsRankDiff', 'MinRDRegret', 'MeanRDRegret', 'MinWDSRegret', 'MeanWDSRegret'])
        rr = pd.DataFrame(rr, columns=G + ['Weight', 'Rule', 'RDMidrank', 'WDSMidrank', 'RankDifference'])
        p = pd.DataFrame(pairs, columns=G + ['PairClass', 'Weight', 'Pairs', 'DifferentScorePairs', 'MeanAbsGap', 'MedianAbsGap', 'MaxAbsGap', 'MedianAbsRankGap', 'MaxAbsRankGap'])
        bb = pd.DataFrame(bins, columns=G + ['Makespan', 'BestMakespan', 'DistinctSchedules', 'PWDSRange', 'UNIRange', 'RDWeightRange'])
        for n, a in [('instance_rank_diagnostics', gr), ('instance_rule_ranks', rr), ('instance_pair_diagnostics', p), ('exact_makespan_bins', bb)]:
            save(a, n + '.csv.gz')
        print('group analysis done', flush=True)
        rng = np.random.default_rng(20261214)

        def boot(h, col, fn):
            a = [g.pivot(index='Instance', columns='Scheme', values=col).to_numpy(float) for _, g in h.groupby('Dataset')]
            x = np.concatenate([v[rng.integers(len(v), size=(B, len(v)))].reshape(B, -1) for v in a], axis=1)
            return np.quantile(fn(x, axis=1), [0.025, 0.975])
        summ = []
        ps = []
        ag = []
        for (mode, w), a in gr.groupby(['Mode', 'Weight']):
            for key, h in list(a.groupby(S)) + [(('All', 'Both'), a)]:
                row = dict(zip(S, key), Mode=mode, Weight=w, Groups=len(h), Defined=h.Rho.notna().sum(), ConstantMakespan=h.ConstantMakespan.sum(), ConstantScore=h.ConstantScore.sum(), MedianRho=q(h.Rho, 0.5), Q1Rho=q(h.Rho, 0.25), Q3Rho=q(h.Rho, 0.75), P05Rho=q(h.Rho, 0.05), P95Rho=q(h.Rho, 0.95), MeanRho=h.Rho.mean(), BestSetChanged=h.BestSetChanged.sum(), BestSetsDisjoint=h.BestSetsDisjoint.sum(), ChangedRate=h.BestSetChanged.mean(), DisjointRate=h.BestSetsDisjoint.mean(), MeanJaccard=h.Jaccard.mean(), MeanAbsRankDiff=h.MeanAbsRankDiff.mean(), MeanRDRegret=h.MeanRDRegret.mean(), MeanWDSRegret=h.MeanWDSRegret.mean(), MeanMinRDRegret=h.MinRDRegret.mean(), MeanMinWDSRegret=h.MinWDSRegret.mean())
                if mode == 'all_rules' and (w == 'PWDS' or key == ('All', 'Both')):
                    for col, fn, lab in [('Rho', np.nanmedian, 'RhoMedian'), ('BestSetChanged', np.mean, 'ChangedRate'), ('BestSetsDisjoint', np.mean, 'DisjointRate'), ('MeanRDRegret', np.mean, 'RDRegret'), ('MeanWDSRegret', np.mean, 'WDSRegret')]:
                        row[lab + 'CI_low'], row[lab + 'CI_high'] = boot(h, col, fn)
                summ.append(row)
        for (cls, w), a in p.groupby(['PairClass', 'Weight']):
            for key, h in list(a.groupby(S)) + [(('All', 'Both'), a)]:
                v = h[h.Pairs > 0]
                n = h.Pairs.sum()
                dif = h.DifferentScorePairs.sum()
                row = dict(zip(S, key), PairClass=cls, Weight=w, Groups=len(h), GroupsWithPairs=len(v), GroupsWithDifferentScore=(h.DifferentScorePairs > 0).sum(), Pairs=n, DifferentScorePairs=dif, DifferentScoreRate=dif / n if n else np.nan, PairWeightedMeanAbsGap=(v.MeanAbsGap * v.Pairs).sum() / n if n else np.nan, MedianGroupMedianAbsGap=q(v.MedianAbsGap, 0.5), MedianGroupMaxAbsGap=q(v.MaxAbsGap, 0.5), P95GroupMaxAbsGap=q(v.MaxAbsGap, 0.95), MaxAbsGap=q(v.MaxAbsGap, 1), MedianGroupMedianAbsRankGap=q(v.MedianAbsRankGap, 0.5), MedianGroupMaxAbsRankGap=q(v.MaxAbsRankGap, 0.5))
                if w == 'PWDS':
                    h = h.assign(AnyDifference=(h.DifferentScorePairs > 0).astype(int))
                    row['AnyDifferenceRate'] = h.AnyDifference.mean()
                    row['AnyDifferenceCI_low'], row['AnyDifferenceCI_high'] = boot(h, 'AnyDifference', np.mean)
                ps.append(row)
        rs = rr.groupby(S + ['Weight', 'Rule']).agg(MeanRDRank=('RDMidrank', 'mean'), MeanWDSRank=('WDSMidrank', 'mean'), MeanRankDifference=('RankDifference', 'mean'), MedianRankDifference=('RankDifference', 'median'), Q1RankDifference=('RankDifference', lambda x: x.quantile(0.25)), Q3RankDifference=('RankDifference', lambda x: x.quantile(0.75)), MeanAbsRankDifference=('RankDifference', lambda x: x.abs().mean())).reset_index()
        for key, g in d.groupby(S):
            mm = g.groupby('Rule')[['RD_percent'] + C].mean()
            for w in W:
                mr = rs[(rs.Dataset == key[0]) & (rs.Scheme == key[1]) & (rs.Weight == w)].set_index('Rule').reindex(mm.index)
                ag.append(dict(zip(S, key), Weight=w, RhoRankOfMeans=rho(ranks(mm.RD_percent), ranks(mm[['WDS_' + w]]))[0], RhoMeanWithinRanks=rho(ranks(mr.MeanRDRank), ranks(mr[['MeanWDSRank']]))[0], ARDLeaders=';'.join(mm.index[abs(mm.RD_percent - mm.RD_percent.min()) <= T]), WDSLeaders=';'.join(mm.index[abs(mm['WDS_' + w] - mm['WDS_' + w].min()) <= T])))
        for n, a in [('rank_summary', summ), ('pair_summary', ps), ('mean_rule_ranks', rs), ('aggregate_ranking_comparison', ag)]:
            save(pd.DataFrame(a), n + '.csv')
        print('summaries done', flush=True)
        ex = pd.DataFrame(ex, columns=G + ['Makespan', 'Spread', 'LowRule', 'HighRule'])
        sel = []
        for s in ['SSGS', 'PSGS']:
            h = ex[(ex.Dataset == 'J30') & (ex.Scheme == s)].copy()
            med = h.Spread.median()
            h['DistanceToMedian'] = abs(h.Spread - med)
            r = h.sort_values(['DistanceToMedian', 'Instance']).iloc[0].to_dict()
            r.update(EligibleInstances=len(h), MedianEligibleSpread=med)
            sel.append(r)
        sel = pd.DataFrame(sel)
        save(sel, 'worked_example_selection.csv')
    z = zipfile.ZipFile(arc)
    base = next((x.rsplit('/', 1)[0] + '/' for x in z.namelist() if x.endswith('/instance_activities.csv')))
    a = pd.read_csv(z.open(base + 'instance_activities.csv'))
    aw = pd.read_csv(wp)
    raw = []
    for chunk in pd.read_csv(gzip.GzipFile(fileobj=z.open(base + 'activity_times.csv.gz')), chunksize=200000):
        h = chunk[chunk.Dataset.eq('J30') & chunk.Instance.isin(sel.Instance)]
        if len(h):
            raw.append(h)
        if sum((len(t) for t in raw)) == len(set(sel.Instance)) * 78 * 32:
            break
    raw = pd.concat(raw)
    profiles = []
    cases = []
    for r in sel.itertuples():
        aa = a[(a.Dataset == r.Dataset) & (a.Instance == r.Instance)].set_index('Activity')
        ww = aw[(aw.Dataset == r.Dataset) & (aw.Instance == r.Instance)].set_index('Activity')
        real = ww.index.sort_values()
        pred = {j: [] for j in aa.index}
        for j, s in aa.Successors.items():
            if pd.notna(s):
                for h in str(s).split():
                    pred[int(h)].append(j)
        fig, axs = plt.subplots(1, 2, figsize=(12, 9), sharex=True, sharey=True, layout='constrained')
        for ax, role, rule in zip(axs, ['lower', 'higher'], [r.LowRule, r.HighRule]):
            rec = d[(d.Dataset == r.Dataset) & (d.Instance == r.Instance) & (d.Scheme == r.Scheme) & (d.Rule == rule)].iloc[0]
            h = raw[(raw.Dataset == r.Dataset) & (raw.Instance == r.Instance) & (raw.Scheme == r.Scheme) & (raw.Rule == rule)].set_index('Activity')
            st = h.Start.loc[real]
            f = h.Finish.loc[real]
            est = ww.EST.loc[real]
            delta = st - est
            ready = pd.Series({j: max((h.Finish.loc[p] for p in pred[j]), default=0) for j in real})
            c = ww.Norm_PWDS.loc[real] * delta
            assert np.isclose(c.sum(), rec.WDS_PWDS, atol=T, rtol=0) and f.max() == rec.Makespan and np.isclose(delta.mean(), rec.WDS_UNI, atol=T, rtol=0)
            for j in real:
                profiles.append(dict(Dataset=r.Dataset, Instance=r.Instance, Scheme=r.Scheme, Rule=rule, Role=role, Activity=j, EST=est[j], Start=st[j], Finish=f[j], Displacement=delta[j], Propagated=ready[j] - est[j], Local=st[j] - ready[j], RawDemand=ww.Weight_RD[j], NormPWDS=ww.Norm_PWDS[j], ContributionPWDS=c[j], ContributionRD=ww.Norm_RD[j] * delta[j], ContributionUNI=delta[j] / len(real), TotalFloat=ww.TotalFloat[j]))
            cases.append(dict(Dataset=r.Dataset, Instance=r.Instance, Scheme=r.Scheme, Rule=rule, Role=role, Makespan=rec.Makespan, ReferenceMakespan=rec.ReferenceMakespan, RD_percent=rec.RD_percent, UNI=rec.WDS_UNI, RDWeight=rec.WDS_RD, PWDS=rec.WDS_PWDS, NET=rec.WDS_NET, LocalPWDS=rec.Local_PWDS, PropPWDS=rec.Prop_PWDS, Top10Share=rec.Top10Share_PWDS, CriticalShare=rec.CriticalShare_PWDS, TopActivity=c.idxmax(), TopContribution=c.max()))
            ax.barh(real, delta, left=est, color='#d8b274', height=0.3, label='Start displacement')
            ax.barh(real, f - st, left=st, color='#47789e', height=0.65, label='Scheduled execution')
            ax.set_title(f'{rule}: PWDS = {rec.WDS_PWDS:.3f}')
            ax.axvline(rec.Makespan, color='0.4', ls='--', lw=0.8)
            ax.set_xlabel('Benchmark time units')
            ax.set_yticks(real)
            ax.grid(axis='x', alpha=0.2)
            ax.legend(loc='lower right', fontsize=8)
        axs[0].invert_yaxis()
        axs[0].set_ylabel('Activity ID')
        fig.suptitle(f'{r.Instance} | {r.Scheme} | identical minimum observed makespan = {r.Makespan}')
        fig.savefig(O / f'example_{r.Scheme}_gantt.png', dpi=220)
        plt.close(fig)
    prof = pd.DataFrame(profiles)
    save(prof, 'worked_example_activity_profiles.csv')
    save(pd.DataFrame(cases), 'worked_example_summary.csv')
    for scheme, h in prof.groupby('Scheme'):
        fig, ax = plt.subplots(figsize=(11, 4.4), layout='constrained')
        h.pivot(index='Activity', columns='Role', values='ContributionPWDS')[['lower', 'higher']].plot.bar(ax=ax, color=['#47789e', '#c08b49'])
        ax.set_ylabel('Normalized PWDS contribution (time units)')
        ax.set_xlabel('Activity ID')
        ax.set_title(f'{h.Instance.iloc[0]} | {scheme}')
        ax.legend(['Lower PWDS', 'Higher PWDS'])
        ax.grid(axis='y', alpha=0.2)
        fig.savefig(O / f'example_{scheme}_contributions.png', dpi=220)
        plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.5), sharex=True, sharey=True, layout='constrained')
    for ax, (key, h) in zip(axs.flat, rs[rs.Weight == 'PWDS'].groupby(S)):
        ax.scatter(h.MeanRDRank, h.MeanWDSRank, s=20, color='#47789e')
        ax.plot([1, 39], [1, 39], ls='--', color='0.6')
        ax.set_title(' / '.join(key))
        ax.set_xlim(1, 39)
        ax.set_ylim(1, 39)
        ax.grid(alpha=0.15)
    fig.supxlabel('Mean within-instance makespan rank')
    fig.supylabel('Mean within-instance PWDS rank')
    fig.savefig(O / 'mean_rank_comparison.png', dpi=300)
    plt.close(fig)
    (O / 'manifest.json').write_text(json.dumps(dict(status='completed', instances=1440, groups=2880, schedules=len(d), master_sha256=sha(src), archive_sha256=sha(arc), weights_sha256=sha(wp), bootstrap_replicates=B, bootstrap_seed=20261214, near_definition='0 < abs(C1-C2)/min(C1,C2) <= 0.01; 0.02 sensitivity', ties='average ranks rounded to 10 decimals; best set tolerance 1e-10; constant correlations undefined', example_selection='J30 separately by SGS; closest to median positive PWDS range among distinct schedules at minimum observed makespan; lexicographic instance tie-break; min and max PWDS chosen', bootstrap='whole instances stratified by size; paired SGS retained for pooled estimates; undefined rho excluded', notes='Distinct schedule pairs within instance-SGS; no external outcome validation; no regeneration.'), indent=2))
    print('Completed', flush=True)
