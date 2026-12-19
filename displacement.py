"""Path-weighted delay score (PWDS), comparator weights, propagated/local displacement,
relative scores, concentration indicators and regression descriptors."""

import argparse, csv, gzip, hashlib, json, math, time, zipfile, platform, io
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def dp(succ, n):
    """Count real predecessor segments and the dummy-inclusive sensitivity terms by length."""
    pred = {j: [] for j in succ}
    sink = n + 2
    for j, hh in succ.items():
        for h in hh:
            assert j < h
            pred[h].append(j)
    C = {}
    B = {}
    P = {1: 1}
    for j in range(2, sink + 1):
        C[j] = [1] + [0] * n
        B[j] = [0] * (n + 1)
        for h in pred[j]:
            if h == 1:
                B[j][0] += 1
            else:
                for k in range(n):
                    C[j][k + 1] += C[h][k]
                    B[j][k + 1] += B[h][k]
        P[j] = sum((P[h] for h in pred[j]))
        assert P[j] > 0 and sum(B[j]) == P[j]
    reachable = {sink}
    for j in range(sink - 1, 0, -1):
        if any((h in reachable for h in succ[j])):
            reachable.add(j)
    assert len(reachable) == sink
    return (C, B, P[sink])

def enumerate_segments(succ, n):
    """Independently enumerate predecessor segments for exact count verification."""
    paths = []
    stack = [(1, [1])]
    sink = n + 2
    while stack:
        j, p = stack.pop()
        if j == sink:
            paths.append(p)
            continue
        for h in succ[j]:
            if h not in p:
                stack.append((h, p + [h]))
    M = defaultdict(set)
    for p in paths:
        for i in range(len(p)):
            for k in range(i, len(p)):
                M[tuple(p[i:k])].add(p[k])
    C = {j: [0] * (n + 1) for j in range(2, sink + 1)}
    B = {j: [0] * (n + 1) for j in range(2, sink + 1)}
    for p, hh in M.items():
        inc = bool(p and p[0] == 1)
        k = len(p) - int(inc)
        for j in hh:
            if j != 1:
                (B if inc else C)[j][k] += 1
    return (C, B, len(paths), len(M))

def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan

def metrics(w, a):
    """Quantify differences between direct demand and path-adjusted weights."""
    p = w / w.sum()
    z = w * a
    z = z / z.sum()
    i, j = np.triu_indices(len(w), 1)
    x = np.round(p, 12)
    y = np.round(z, 12)
    u = np.sign(x[i] - x[j])
    v = np.sign(y[i] - y[j])
    r = rankdata(x)
    s = rankdata(y)
    return dict(pearson=corr(p, z), spearman=corr(r, s), rank_changed=int((r != s).sum()), strict_reversal=int((u * v < 0).sum()), ties_broken=int(((u == 0) & (v != 0)).sum()), ties_created=int(((u != 0) & (v == 0)).sum()), pairs=len(i), top_changed=int(not np.array_equal(x == x.max(), y == y.max())), total_variation=float(abs(p - z).sum() / 2), max_abs_rank_shift=float(abs(r - s).max()))

def calculate_path_weights(archive, out):
    """Compute and independently verify both path factors, and summarize their differentiation."""
    out.mkdir(exist_ok=True, parents=True)
    z = zipfile.ZipFile(archive)
    base = next((x.rsplit('/', 1)[0] + '/' for x in z.namelist() if x.endswith('/instance_activities.csv')))
    A = pd.read_csv(z.open(base + 'instance_activities.csv'))
    S = pd.read_csv(z.open(base + 'schedule_metrics.csv'))
    assert len(A) == 89280 and len(S) == 112320 and S.Feasible.eq(1).all()
    ar = []
    ir = []
    wm = {}
    for (ds, inst), g in A.groupby(['Dataset', 'Instance'], sort=False):
        g = g.sort_values('Activity')
        n = int(ds[1:])
        assert list(g.Activity) == list(range(1, n + 3)) and list(g.IsDummy) == [1] + [0] * n + [1]
        succ = {int(r.Activity): [int(h) for h in str(r.Successors).split()] if pd.notna(r.Successors) else [] for r in g.itertuples()}
        t = time.perf_counter()
        C, B, pc = dp(succ, n)
        c = np.array([1 / (n * math.comb(n - 1, k)) for k in range(n)])
        cm = np.array([C[j][:n] for j in range(2, n + 2)], dtype=float)
        bm = np.array([B[j][:n] for j in range(2, n + 2)], dtype=float)
        a = cm @ c
        b = bm @ c
        l = a + b
        td = time.perf_counter() - t
        t = time.perf_counter()
        CE, BE, pe, ms = enumerate_segments(succ, n)
        le = np.array([np.array(CE[j][:n]) + np.array(BE[j][:n]) for j in range(2, n + 2)]) @ c
        te = time.perf_counter() - t
        assert C == CE and B == BE and (pc == pe) and np.allclose(l, le, rtol=1e-14, atol=1e-15)
        real = g.iloc[1:-1]
        q = real[['R1', 'R2', 'R3', 'R4']].to_numpy(float)
        w = q.sum(axis=1)
        assert w.sum() > 0
        for kind, mat, f in [('legacy', cm + bm, l), ('dummy_free', cm, a)]:
            m = metrics(w, f)
            con = mat * c
            shares = np.column_stack([con[:, 0], con[:, 1], con[:, 2:].sum(axis=1)]) / f[:, None]
            ir.append(dict(Dataset=ds, Instance=inst, Variant=kind, n=n, paths=pc, distinct_raw_prefixes=ms, segment_activity_pairs=int(mat.sum()), path_factor_mean=f.mean(), path_factor_sd=f.std(), path_factor_cv=f.std() / f.mean(), path_factor_min=f.min(), path_factor_max=f.max(), k0_share_mean=shares[:, 0].mean(), k1_share_mean=shares[:, 1].mean(), k2plus_share_mean=shares[:, 2].mean(), dp_seconds=td, enum_seconds=te, **m))
            for ix, j in enumerate(real.Activity):
                ar.append(dict(Dataset=ds, Instance=inst, Activity=j, Variant=kind, PathFactor=f[ix], SourcePrefixFactor=b[ix] if kind == 'legacy' else 0, SegmentCount=int(mat[ix].sum()), K0Count=int(mat[ix, 0]), K1Count=int(mat[ix, 1]), K2plusCount=int(mat[ix, 2:].sum()), K0Share=shares[ix, 0], K1Share=shares[ix, 1], K2plusShare=shares[ix, 2], RDWeight=w[ix], PathWeight=w[ix] * f[ix], NormalizedRD=w[ix] / w.sum(), NormalizedPath=w[ix] * f[ix] / np.dot(w, f), **{f'Phi_R{r + 1}': q[ix, r] * f[ix] for r in range(4)}))
        wm[ds, inst] = (g.EST.to_numpy()[1:-1], w, l, a)
    acts = pd.DataFrame(ar)
    ins = pd.DataFrame(ir)
    acts.to_csv(out / 'activity_weights.csv', index=False)
    ins.to_csv(out / 'instance_path_diagnostics.csv', index=False)
    print('Exact counts verified:', len(wm), flush=True)
    summ = []
    for (ds, v), g in ins.groupby(['Dataset', 'Variant']):
        aa = acts[(acts.Dataset == ds) & (acts.Variant == v)]
        summ.append(dict(Dataset=ds, Variant=v, Instances=len(g), Activities=len(aa), PathFactorMean=aa.PathFactor.mean(), PathFactorSD=aa.PathFactor.std(ddof=0), PathFactorMedian=aa.PathFactor.median(), PathFactorMin=aa.PathFactor.min(), PathFactorMax=aa.PathFactor.max(), CV_median=g.path_factor_cv.median(), CV_min=g.path_factor_cv.min(), CV_max=g.path_factor_cv.max(), K0_pct=100 * aa.K0Share.mean(), K1_pct=100 * aa.K1Share.mean(), K2plus_pct=100 * aa.K2plusShare.mean(), Pearson_median=g.pearson.median(), Pearson_min=g.pearson.min(), Spearman_median=g.spearman.median(), Spearman_min=g.spearman.min(), Correlation_defined=g.spearman.notna().sum(), Instances_rank_change=(g.rank_changed > 0).sum(), Activities_rank_changed=g.rank_changed.sum(), Instances_strict_reversal=(g.strict_reversal > 0).sum(), Strict_reversals=g.strict_reversal.sum(), Pairs=g.pairs.sum(), Ties_broken=g.ties_broken.sum(), Ties_created=g.ties_created.sum(), Top_set_changed=g.top_changed.sum(), TV_median=g.total_variation.median(), TV_max=g.total_variation.max(), Paths_min=g.paths.min(), Paths_median=g.paths.median(), Paths_max=g.paths.max(), Segments_median=g.segment_activity_pairs.median(), Segments_max=g.segment_activity_pairs.max(), Enum_median_sec=g.enum_seconds.median(), Enum_max_sec=g.enum_seconds.max(), DP_median_sec=g.dp_seconds.median(), DP_max_sec=g.dp_seconds.max()))
    pd.DataFrame(summ).to_csv(out / 'summary_by_dataset.csv', index=False)
    rows = []
    reader = csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=z.open(base + 'activity_times.csv.gz'))))
    assert next(reader) == ['Dataset', 'Instance', 'Scheme', 'Rule', 'Activity', 'Start', 'Finish', 'SequencePosition', 'IsDummy']
    for (ds, inst), g in S.groupby(['Dataset', 'Instance'], sort=False):
        est, w, l, a = wm[ds, inst]
        n = len(w)
        T = []
        for r in g.itertuples(index=False):
            lines = [next(reader) for _ in range(n + 2)]
            assert all((tuple(x[:4]) == (ds, inst, r.Scheme, r.Rule) for x in lines))
            assert [int(x[4]) for x in lines] == list(range(1, n + 3))
            T.append([int(x[5]) for x in lines[1:-1]])
        D = np.array(T) - est
        assert (D >= 0).all()
        scores = np.column_stack([D @ w / w.sum(), D @ (w * l) / np.dot(w, l), D @ (w * a) / np.dot(w, a), D.mean(axis=1)])
        for r, v in zip(g.itertuples(index=False), scores):
            rows.append([ds, inst, r.Scheme, r.Rule, *v])
    assert next(reader, None) is None
    sc = pd.DataFrame(rows, columns=['Dataset', 'Instance', 'Scheme', 'Rule', 'WDS_RD', 'PWDS_legacy', 'PWDS_dummy_free', 'WDS_uniform'])
    assert len(sc) == 112320
    sc = sc.merge(S[['Dataset', 'Instance', 'Scheme', 'Rule', 'Makespan', 'RD_percent', 'CPM', 'ScheduleID']], on=['Dataset', 'Instance', 'Scheme', 'Rule'], validate='one_to_one')
    sc.to_csv(out / 'schedule_weight_comparison.csv', index=False)
    ss = []
    for (ds, sg), g in sc.groupby(['Dataset', 'Scheme']):
        for v in ['PWDS_legacy', 'PWDS_dummy_free']:
            diff = g[v] - g.WDS_RD
            nonzero = g.WDS_RD > 1e-12
            rules = g.groupby('Rule')[[v, 'WDS_RD']].mean()
            rr = []
            changed = 0
            eligible = 0
            for _, h in g.groupby('Instance'):
                x = h[v].to_numpy()
                y = h.WDS_RD.to_numpy()
                rr.append(corr(rankdata(np.round(x, 10)), rankdata(np.round(y, 10))))
                changed += int(not np.array_equal(np.isclose(x, x.min(), atol=1e-10, rtol=0), np.isclose(y, y.min(), atol=1e-10, rtol=0)))
                eligible += int(np.ptp(y) > 1e-10 or np.ptp(x) > 1e-10)
            rr = np.array(rr)
            ss.append(dict(Dataset=ds, Scheme=sg, Variant=v, Schedules=len(g), ZeroRDWeightDelay=(~nonzero).sum(), MeanAbsDiff=diff.abs().mean(), MedianAbsDiff=diff.abs().median(), MaxAbsDiff=diff.abs().max(), MeanAbsRelativeDiff_pct=100 * (diff[nonzero].abs() / g.loc[nonzero, 'WDS_RD']).mean(), DifferentScores=(diff.abs() > 1e-10).sum(), AggregateRuleSpearman=corr(rankdata(rules[v].round(10)), rankdata(rules.WDS_RD.round(10))), WithinInstanceSpearmanMedian=np.nanmedian(rr), WithinInstanceSpearmanDefined=np.isfinite(rr).sum(), BestSetChanged=changed, NonconstantEither=eligible))
    pd.DataFrame(ss).to_csv(out / 'schedule_comparison_summary.csv', index=False)
    (out / 'manifest.json').write_text(json.dumps(dict(status='completed', instances=len(wm), unique_real_activities=len(acts) // 2, schedules=len(sc), exact_count_agreement=len(wm), archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, runtime_scope='DP count and factor calculation; enumeration path construction, prefix mapping, count and factor calculation; excludes original dense matrix construction and disk I/O', timing_environment=platform.platform(), rank_tolerance='activity normalized weights rounded to 12 decimals; schedule scores rounded to 10 decimals for correlations; best-set tolerance 1e-10', variants=['legacy includes source in segment identity but not coefficient size', 'dummy_free strips source before deduplication']), indent=2))
    print('Done', len(sc), flush=True)

def evaluate_weights(archive, path_dir, out):
    """Apply nine weighting specifications and the dummy-inclusive sensitivity; calculate displacement components."""
    import csv, gzip, io, json, hashlib, zipfile, math, time, platform, argparse
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy.stats import rankdata
    K = ['Dataset', 'Instance', 'Scheme', 'Rule']
    AK = ['Dataset', 'Instance', 'Activity']
    N = ['UNI', 'RD', 'NET', 'PWDS', 'RWC', 'CNRD', 'TF', 'RN', 'PCN', 'Legacy']
    OLD = {'UNI': 'WDS_uniform', 'RD': 'WDS_RD', 'PWDS': 'PWDS_dummy_free', 'Legacy': 'PWDS_legacy'}
    FORM = ['1', 'sum(q)', '1+TS_real', 'a*sum(q)', 'duration*sum(q)', 'sum(q/Q)', '1/(1+TF)', '(1+TS_real)*sum(q)', 'a*sum(q/Q)', 'a_legacy*sum(q)']

    def sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1024 ** 2), b''):
                h.update(b)
        return h.hexdigest()

    def rho(x, y):
        x = rankdata(np.round(x, 10))
        y = rankdata(np.round(y, 10))
        return np.corrcoef(x, y)[0, 1] if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan
    t = time.perf_counter()
    out.mkdir(exist_ok=True, parents=True)
    h = sha(archive)
    assert h == json.loads((path_dir / 'manifest.json').read_text())['archive_sha256']
    z = zipfile.ZipFile(archive)
    base = next((x.rsplit('/', 1)[0] + '/' for x in z.namelist() if x.endswith('/instance_activities.csv')))
    A = pd.read_csv(z.open(base + 'instance_activities.csv'))
    S = pd.read_csv(z.open(base + 'schedule_metrics.csv'))
    O = pd.read_csv(path_dir / 'schedule_weight_comparison.csv')
    W = pd.read_csv(path_dir / 'activity_weights.csv', usecols=AK + ['Variant', 'PathFactor', 'RDWeight', 'PathWeight', 'NormalizedPath'])
    assert len(A) == 89280 and len(S) == len(O) == 112320 and (len(W) == 172800) and S.Feasible.eq(1).all() and (not A.duplicated(AK).any()) and (not W.duplicated(AK + ['Variant']).any()) and (not S.duplicated(K).any())
    O = S[K + ['ScheduleID', 'Makespan', 'CPM', 'RD_percent']].merge(O, on=K, validate='one_to_one', suffixes=('', '_old'), sort=False)
    assert len(O) == len(S) and (O.ScheduleID == O.ScheduleID_old).all() and (O.Makespan == O.Makespan_old).all() and (O.CPM == O.CPM_old).all() and np.allclose(O.RD_percent, O.RD_percent_old, atol=1e-10, rtol=0)
    ag = {k: g.sort_values('Activity') for k, g in A.groupby(['Dataset', 'Instance'], sort=False)}
    wg = {k: g.sort_values('Activity') for k, g in W.groupby(['Dataset', 'Instance', 'Variant'], sort=False)}
    ar = []
    ir = []
    sr = []
    cache = []
    err = 0.0
    chk = 0.0
    rows = 0
    zero_cap = 0
    tested = set()
    reader = csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=z.open(base + 'activity_times.csv.gz'))))
    assert next(reader) == K + ['Activity', 'Start', 'Finish', 'SequencePosition', 'IsDummy']
    for i, (key, g) in enumerate(S.groupby(['Dataset', 'Instance'], sort=False)):
        ds, inst = key
        n = int(ds[1:])
        a = ag[key]
        r = a.iloc[1:-1]
        assert len(g) == 78 and len(a) == n + 2 and np.array_equal(a.Activity, np.arange(1, n + 3)) and np.array_equal(a.IsDummy, np.r_[1, np.zeros(n, dtype=int), 1])
        assert g.groupby('Scheme').size().eq(39).all()
        q = r[['R1', 'R2', 'R3', 'R4']].to_numpy(float)
        cap = r[['Q_R1', 'Q_R2', 'Q_R3', 'Q_R4']].to_numpy(float)
        assert (cap == cap[0]).all() and (q >= 0).all() and (cap >= q).all()
        zero_cap += int((cap[0] == 0).sum())
        rd = q.sum(axis=1)
        cn = np.divide(q, cap, out=np.zeros_like(q), where=cap > 0).sum(axis=1)
        d = r.Duration.to_numpy()
        tf = r.TotalFloat.to_numpy()
        assert (d > 0).all() and (tf >= 0).all()
        succ = {int(j): list(map(int, str(s).split())) if pd.notna(s) else [] for j, s in zip(a.Activity, a.Successors)}
        reach = {}
        pred = [[] for j in range(n + 2)]
        for j, hs in succ.items():
            for x in hs:
                assert j < x
                pred[x - 1].append(j - 1)
        for j in range(n + 2, 0, -1):
            reach[j] = set()
            for x in succ[j]:
                reach[j].add(x)
                reach[j].update(reach[x])
        ts = np.array([len(reach[j] - {1, n + 2}) for j in r.Activity])
        net = 1 + ts
        w = wg[ds, inst, 'dummy_free']
        l = wg[ds, inst, 'legacy']
        assert np.array_equal(w.Activity, r.Activity) and np.array_equal(l.Activity, r.Activity) and np.array_equal(w.RDWeight, rd) and np.array_equal(l.RDWeight, rd)
        pf = w.PathFactor.to_numpy()
        lf = l.PathFactor.to_numpy()
        raw = np.column_stack([np.ones(n), rd, net, w.PathWeight, d * rd, cn, 1 / (1 + tf), net * rd, pf * cn, l.PathWeight])
        den = raw.sum(axis=0)
        assert (den > 0).all() and (raw >= 0).all()
        p = raw / den
        assert np.allclose(p.sum(axis=0), 1, atol=1e-12, rtol=0) and np.allclose(p[:, 3], w.NormalizedPath, atol=1e-12, rtol=0) and np.allclose(p[:, 9], l.NormalizedPath, atol=1e-12, rtol=0)
        df = r[AK + ['Duration', 'TotalFloat', 'EST', 'R1', 'R2', 'R3', 'R4', 'Q_R1', 'Q_R2', 'Q_R3', 'Q_R4']].copy()
        df['TS_real'] = ts
        df['PathFactor'] = pf
        df['LegacyPathFactor'] = lf
        for k, name in enumerate(N):
            df['Weight_' + name] = raw[:, k]
            df['Norm_' + name] = p[:, k]
            ir.append([ds, inst, name, n, den[k], int((raw[:, k] == 0).sum()), p[:, k].max(), 1 / np.square(p[:, k]).sum(), np.abs(p[:, k] - p[:, 1]).sum() / 2, rho(p[:, k], p[:, 1])])
        ar.append(df)
        st = []
        for row in g.itertuples(index=False):
            lines = [next(reader) for _ in range(n + 2)]
            assert all((tuple(x[:4]) == (ds, inst, row.Scheme, row.Rule) for x in lines)) and [int(x[4]) for x in lines] == list(range(1, n + 3))
            st.append([int(x[5]) for x in lines])
            rows += n + 2
        st = np.array(st)
        est = a.EST.to_numpy()
        finish = st + a.Duration.to_numpy()
        ready = np.zeros_like(st)
        for j, pp in enumerate(pred):
            if pp:
                ready[:, j] = finish[:, pp].max(axis=1)
        D = (st - est)[:, 1:-1]
        P = (ready - est)[:, 1:-1]
        L = (st - ready)[:, 1:-1]
        assert (D >= 0).all() and (P >= 0).all() and (L >= 0).all() and np.array_equal(D, P + L)
        sub = O.iloc[g.index]
        assert np.array_equal(sub[K].to_numpy(), g[K].to_numpy())
        v = np.column_stack([sub[OLD[name]].to_numpy() if name in OLD else D @ p[:, k] for k, name in enumerate(N)])
        if ds not in tested:
            chk = max(chk, float(np.abs(D @ p - v).max()))
            assert chk < 1e-10
            tested.add(ds)
        ss = g[K + ['ScheduleID', 'Makespan', 'CPM', 'ReferenceMakespan', 'ReferenceStatus', 'RD_percent', 'RD_CPM_percent']].copy()
        for k, name in enumerate(N):
            ss['WDS_' + name] = v[:, k]
        sr.append(ss)
        pp = P @ p
        ll = L @ p
        err = max(err, float(np.abs(pp + ll - v).max()))
        assert err < 1e-10
        c = g[K].copy()
        c['DispMean'] = sub.WDS_uniform.to_numpy()
        c['DispSD'] = D.std(axis=1)
        c['DispMax'] = D.max(axis=1)
        c['DispTotal'] = D.sum(axis=1)
        c['NumDisplaced'] = (D > 0).sum(axis=1)
        for k, name in enumerate(N):
            ct = D * p[:, k]
            total = v[:, k]
            top = int(math.ceil(0.1 * n))
            c['Prop_' + name] = pp[:, k]
            c['Local_' + name] = ll[:, k]
            c['Relative_' + name] = 100 * total / g.CPM.to_numpy()
            c['MaxContribution_' + name] = ct.max(axis=1)
            c['CriticalShare_' + name] = np.divide(ct[:, tf == 0].sum(axis=1), total, out=np.full(len(g), np.nan), where=total > 1e-12)
            c['Top10Share_' + name] = np.divide(np.partition(ct, n - top, axis=1)[:, n - top:].sum(axis=1), total, out=np.full(len(g), np.nan), where=total > 1e-12)
        cache.append(c)
        if (i + 1) % 240 == 0:
            print('Processed', i + 1, flush=True)
    assert next(reader, None) is None and rows == 6963840
    acts = pd.concat(ar, ignore_index=True)
    ins = pd.DataFrame(ir, columns=['Dataset', 'Instance', 'Weighting', 'Activities', 'RawWeightSum', 'ZeroWeightActivities', 'MaxNormalizedWeight', 'EffectiveActivityCount', 'TV_from_RD', 'Spearman_from_RD'])
    sc = pd.concat(sr, ignore_index=True)
    ca = pd.concat(cache, ignore_index=True)
    assert len(acts) == 86400 and len(ins) == 14400 and (len(sc) == len(ca) == 112320)
    for name, df in [('alternative_activity_weights', acts), ('schedule_weight_scores', sc), ('displacement_components', ca)]:
        df.to_csv(out / (name + '.csv.gz'), index=False, compression={'method': 'gzip', 'compresslevel': 3, 'mtime': 0})
    ins.to_csv(out / 'instance_weight_diagnostics.csv', index=False)
    pd.DataFrame({'Weighting': N, 'Formula': FORM, 'Role': ['primary'] * 9 + ['sensitivity']}).to_csv(out / 'weighting_definitions.csv', index=False)
    ins.groupby(['Dataset', 'Weighting']).agg(Instances=('Instance', 'size'), ZeroWeightActivities=('ZeroWeightActivities', 'sum'), MedianEffectiveActivityCount=('EffectiveActivityCount', 'median'), MedianMaxNormalizedWeight=('MaxNormalizedWeight', 'median'), MedianTV_from_RD=('TV_from_RD', 'median'), MedianWeightSpearman_from_RD=('Spearman_from_RD', 'median')).reset_index().to_csv(out / 'weight_summary.csv', index=False)
    cols = ['WDS_' + x for x in N]
    rule = sc.groupby(['Dataset', 'Scheme', 'Rule'])[cols + ['RD_percent']].mean().reset_index()
    for col in cols:
        rule[col + '_rank'] = rule.groupby(['Dataset', 'Scheme'])[col].transform(lambda x: rankdata(np.round(x, 10), method='min')).astype(int)
    rule.to_csv(out / 'rule_weighted_delay_summary.csv', index=False)
    summ = []
    pair = []
    for (ds, sg), g in sc.groupby(['Dataset', 'Scheme']):
        gg = rule[(rule.Dataset == ds) & (rule.Scheme == sg)]
        groups = list(g.groupby('Instance'))
        for name in N:
            col = 'WDS_' + name
            x = g[col]
            minv = gg[col].min()
            leaders = ';'.join(gg.loc[np.isclose(gg[col], minv, atol=1e-10, rtol=0), 'Rule'])
            summ.append([ds, sg, name, len(g), x.mean(), x.median(), x.std(ddof=0), int((x <= 1e-12).sum()), leaders, minv, rho(gg[col], gg.WDS_RD), rho(gg[col], gg.WDS_UNI)])
        for name, ref in [(x, 'RD') for x in N if x != 'RD'] + [(x, 'UNI') for x in N if x not in ('RD', 'UNI')] + [('PCN', 'CNRD')]:
            col = 'WDS_' + name
            refcol = 'WDS_' + ref
            diff = (g[col] - g[refcol]).abs()
            rhos = []
            best = 0
            disjoint = 0
            for _, a in groups:
                x = a[col].to_numpy()
                y = a[refcol].to_numpy()
                rhos.append(rho(x, y))
                bx = np.isclose(x, x.min(), atol=1e-10, rtol=0)
                by = np.isclose(y, y.min(), atol=1e-10, rtol=0)
                best += int(not np.array_equal(bx, by))
                disjoint += int(not (bx & by).any())
            rr = np.array(rhos)
            pair.append([ds, sg, name, ref, len(g), int((diff > 1e-10).sum()), diff.mean(), diff.max(), rho(gg[col], gg[refcol]), np.nanmedian(rr), int(np.isfinite(rr).sum()), best, disjoint, len(groups)])
    pd.DataFrame(summ, columns=['Dataset', 'Scheme', 'Weighting', 'Schedules', 'MeanWDS', 'MedianWDS', 'SD_WDS', 'ZeroScores', 'LeadingRules', 'LeadingRuleMeanWDS', 'AggregateSpearman_RD', 'AggregateSpearman_UNI']).to_csv(out / 'weighting_score_summary.csv', index=False)
    pd.DataFrame(pair, columns=['Dataset', 'Scheme', 'Weighting', 'Comparator', 'Schedules', 'DifferentScores', 'MeanAbsDifference', 'MaxAbsDifference', 'AggregateSpearman', 'MedianWithinInstanceSpearman', 'DefinedWithinInstanceSpearman', 'BestSetChanged', 'BestSetsDisjoint', 'InstanceGroups']).to_csv(out / 'weighting_comparisons.csv', index=False)
    pcmp = pd.read_csv(out / 'weighting_comparisons.csv')
    overall = pcmp.groupby(['Comparator', 'Weighting']).agg(lo=('AggregateSpearman', 'min'), hi=('AggregateSpearman', 'max'), mlo=('MedianWithinInstanceSpearman', 'min'), mhi=('MedianWithinInstanceSpearman', 'max'), changed=('BestSetChanged', 'sum'), disjoint=('BestSetsDisjoint', 'sum'), diff=('MeanAbsDifference', 'mean'), maxdiff=('MaxAbsDifference', 'max'), defined=('DefinedWithinInstanceSpearman', 'sum')).reset_index()
    overall['changed_pct'] = 100 * overall.changed / 2880
    overall['disjoint_pct'] = 100 * overall.disjoint / 2880
    overall.to_csv(out / 'overall_comparison_summary.csv', index=False)
    manifest = dict(status='completed', archive_sha256=h, path_activity_weights_sha256=sha(path_dir / 'activity_weights.csv'), path_schedule_scores_sha256=sha(path_dir / 'schedule_weight_comparison.csv'), instances=len(ag), real_activities=len(acts), schedules=len(sc), activity_rows_read=rows, primary_schemes=9, legacy_schemes=1, additional_weighting_schemes=[x for x in N if x not in OLD], reused_scores=list(OLD), zero_capacity_instance_resource_count=zero_cap, all_weight_denominators_positive=True, reference_score_check_instances=len(tested), reference_score_sample_max_abs_error=chk, decomposition_max_abs_error=err, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, elapsed_seconds=time.perf_counter() - t, notes='No schedules or path factors regenerated; displacement cache prepared. Shares are fractions; undefined at zero total. Rank scores rounded to 10 decimals; best-set tolerance 1e-10.')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)

def assemble_dataset(archive, weight_dir, out):
    """Verify decomposition and assemble the statistical analysis dataset."""
    import argparse, hashlib, json, zipfile, gzip, platform, time, math
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy.stats import spearmanr
    K = ['Dataset', 'Instance', 'Scheme', 'Rule']
    G = ['Dataset', 'Scheme']
    I = ['Dataset', 'Instance']
    N = ['UNI', 'RD', 'NET', 'PWDS', 'RWC', 'CNRD', 'TF', 'RN', 'PCN', 'Legacy']
    T = 1e-10

    def sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1048576), b''):
                h.update(b)
        return h.hexdigest()

    def rho(x, y):
        x = np.round(x, 10)
        y = np.round(y, 10)
        return spearmanr(x, y).statistic if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan
    t = time.perf_counter()
    out.mkdir(exist_ok=True, parents=True)
    assert sha(archive) == json.loads((weight_dir / 'manifest.json').read_text())['archive_sha256']
    z = zipfile.ZipFile(archive)
    base = next((x.rsplit('/', 1)[0] + '/' for x in z.namelist() if x.endswith('/instance_activities.csv')))
    S = pd.read_csv(z.open(base + 'schedule_metrics.csv'))
    A = pd.read_csv(z.open(base + 'instance_activities.csv'))
    W = pd.read_csv(weight_dir / 'schedule_weight_scores.csv.gz')
    C = pd.read_csv(weight_dir / 'displacement_components.csv.gz')
    AW = pd.read_csv(weight_dir / 'alternative_activity_weights.csv.gz')
    assert len(S) == len(W) == len(C) == 112320 and len(A) == 89280 and (len(AW) == 86400)
    for d in (S, W, C):
        assert not d.duplicated(K).any() and d.groupby(I + ['Scheme']).size().eq(39).all()
    assert S.Feasible.eq(1).all() and S.groupby('Dataset').Instance.nunique().eq(480).all()
    D = S.merge(W, on=K, validate='one_to_one', suffixes=('', '_old'))
    assert len(D) == len(S)
    for c in ['ScheduleID', 'Makespan', 'CPM', 'ReferenceMakespan', 'ReferenceStatus', 'RD_percent', 'RD_CPM_percent']:
        a, b = (D[c], D[c + '_old'])
        assert np.allclose(a, b, rtol=0, atol=T) if pd.api.types.is_numeric_dtype(a) else a.equals(b)
        D.drop(columns=c + '_old', inplace=True)
    D = D.merge(C, on=K, validate='one_to_one')
    assert len(D) == len(S)
    n = D.Dataset.str[1:].astype(int)
    assert (D.CPM > 0).all() and np.allclose(D.DispTotal, D.DispMean * n, atol=T, rtol=0) and np.allclose(D.DispMean, D.WDS_UNI, atol=T, rtol=0)
    assert (D[['DispMean', 'DispSD', 'DispMax', 'DispTotal', 'NumDisplaced']] >= 0).all().all() and (D.NumDisplaced <= n).all() and (D.DispMax + T >= D.DispMean).all()
    errors = []
    summ = []
    ranks = []
    rules = []
    extra = {}
    for m in N:
        v, p, l, r, mx, cs, ts = [D[c + '_' + m] for c in ['WDS', 'Prop', 'Local', 'Relative', 'MaxContribution', 'CriticalShare', 'Top10Share']]
        pos = v > 1e-12
        e1 = float(abs(v - p - l).max())
        e2 = float(abs(r - 100 * v / D.CPM).max())
        assert max(e1, e2) < T and np.isfinite(np.column_stack([v, p, l, r, mx])).all() and (np.column_stack([v, p, l, r, mx]) >= -T).all()
        assert (mx <= v + T).all() and (mx + T >= v / n).all()
        for share in (cs, ts):
            assert share.notna().equals(pos) and share[pos].between(-T, 1 + T).all()
        assert (ts[pos] + T >= np.ceil(0.1 * n[pos]) / n[pos]).all() and (ts[pos] + T >= mx[pos] / v[pos]).all()
        for name, val in [('LocalShare', l), ('PropShare', p), ('MaxShare', mx)]:
            extra[name + '_' + m] = np.divide(val, v, out=np.full(len(D), np.nan), where=pos)
        errors.append(dict(Weighting=m, MaxDecompositionError=e1, MaxRelativeError=e2, PositiveScores=int(pos.sum()), ZeroScores=int((~pos).sum())))
        for key, g in D.groupby(G, sort=True):
            a, b, c, s = [g[x + '_' + m] for x in ['WDS', 'Prop', 'Local', 'Relative']]
            ok = a > 1e-12
            idx = g.index
            summ.append(dict(Dataset=key[0], Scheme=key[1], Weighting=m, Schedules=len(g), PositiveScores=int(ok.sum()), ZeroScores=int((~ok).sum()), MeanAbsolute=a.mean(), MeanRelative=s.mean(), MedianRelative=s.median(), MeanPropagated=b.mean(), MeanLocal=c.mean(), PooledLocalShare=c.sum() / a.sum(), MedianLocalShare=np.nanmedian(extra['LocalShare_' + m][idx]), MedianMaxContribution=g['MaxContribution_' + m].median(), MedianMaxShare=np.nanmedian(extra['MaxShare_' + m][idx]), MedianCriticalShare=g['CriticalShare_' + m].median(), MedianTop10Share=g['Top10Share_' + m].median()))
            means = g.groupby('Rule')[[x + '_' + m for x in ['WDS', 'Relative', 'Prop', 'Local']]].mean()
            cols = ['WDS_' + m, 'Relative_' + m, 'Local_' + m]
            best = [set(means.index[np.isclose(means[col], means[col].min(), atol=T, rtol=0)]) for col in cols]
            h = g.sort_values(['Instance', 'Rule'])
            x = h[cols[0]].to_numpy().reshape(-1, 39)
            y = h[cols[1]].to_numpy().reshape(-1, 39)
            ell = h[cols[2]].to_numpy().reshape(-1, 39)
            scale = 100 / h.CPM.to_numpy().reshape(-1, 39)
            assert (scale == scale[:, [0]]).all()
            dx = x[:, :, None] - x[:, None, :]
            dy = (y / scale)[:, :, None] - (y / scale)[:, None, :]
            chg = int(np.any(np.where(abs(dx) <= T, 0, np.sign(dx)) != np.where(abs(dy) <= T, 0, np.sign(dy)), axis=(1, 2)).sum())
            assert chg == 0
            bx = np.isclose(x, x.min(axis=1, keepdims=True), atol=T, rtol=0)
            bl = np.isclose(ell, ell.min(axis=1, keepdims=True), atol=T, rtol=0)
            ranks.append(dict(Dataset=key[0], Scheme=key[1], Weighting=m, AggregateRhoAbsoluteRelative=rho(means[cols[0]], means[cols[1]]), AggregateRhoAbsoluteLocal=rho(means[cols[0]], means[cols[2]]), AbsoluteLeadingRules=';'.join(sorted(best[0])), RelativeLeadingRules=';'.join(sorted(best[1])), LocalLeadingRules=';'.join(sorted(best[2])), AbsoluteRelativeBestSetChanged=int(best[0] != best[1]), WithinInstanceAbsoluteRelativeOrderingChanged=chg, WithinInstanceLocalBestSetChanged=int(np.any(bx != bl, axis=1).sum()), WithinInstanceLocalBestSetsDisjoint=int((~np.any(bx & bl, axis=1)).sum())))
            for rule, row in means.iterrows():
                rules.append(dict(Dataset=key[0], Scheme=key[1], Weighting=m, Rule=rule, MeanAbsolute=row[cols[0]], MeanRelative=row[cols[1]], MeanPropagated=row['Prop_' + m], MeanLocal=row[cols[2]]))
    D = pd.concat([D, pd.DataFrame(extra, index=D.index)], axis=1)
    print('Full cache consistency passed.', flush=True)
    ds, inst = S[I].iloc[0]
    aa = A[(A.Dataset == ds) & (A.Instance == inst)].sort_values('Activity')
    ww = AW[(AW.Dataset == ds) & (AW.Instance == inst)].sort_values('Activity')
    dd = D[(D.Dataset == ds) & (D.Instance == inst)].set_index(['Scheme', 'Rule'])
    raw = pd.read_csv(gzip.GzipFile(fileobj=z.open(base + 'activity_times.csv.gz')), nrows=len(aa) * 78)
    assert raw.Dataset.eq(ds).all() and raw.Instance.eq(inst).all()
    pred = {int(j): [] for j in aa.Activity}
    for row in aa.itertuples():
        for h in str(row.Successors).split() if pd.notna(row.Successors) else []:
            pred[int(h)].append(int(row.Activity))
    sample = []
    for (sg, rule), h in raw.groupby(['Scheme', 'Rule']):
        h = h.set_index('Activity')
        st = h.Start
        f = h.Finish
        est = aa.set_index('Activity').EST
        real = ww.Activity.to_numpy()
        assert np.array_equal((f - st).sort_index(), aa.Duration)
        delta = (st - est).loc[real].to_numpy()
        ready = np.array([max((f.loc[x] for x in pred[j]), default=0) for j in real])
        prop = ready - est.loc[real].to_numpy()
        local = st.loc[real].to_numpy() - ready
        assert np.array_equal(delta, prop + local) and min(prop.min(), local.min()) >= 0
        for m in N:
            norm = ww['Norm_' + m].to_numpy()
            ct = norm * delta
            total = ct.sum()
            top = math.ceil(0.1 * len(real))
            expected = np.array([total, norm @ prop, norm @ local, 100 * total / dd.loc[(sg, rule), 'CPM'], ct.max(), ct[ww.TotalFloat.to_numpy() == 0].sum() / total if total > 1e-12 else np.nan, np.sort(ct)[-top:].sum() / total if total > 1e-12 else np.nan])
            actual = dd.loc[(sg, rule), [c + '_' + m for c in ['WDS', 'Prop', 'Local', 'Relative', 'MaxContribution', 'CriticalShare', 'Top10Share']]].to_numpy(float)
            assert np.allclose(expected, actual, atol=T, rtol=0, equal_nan=True)
            sample.append(dict(Dataset=ds, Instance=inst, Scheme=sg, Rule=rule, Weighting=m, MaxAbsError=np.nanmax(abs(expected - actual))))
    feats = []
    awg = AW.groupby(I)
    for (ds, inst), a in A.groupby(I, sort=False):
        real = a[a.IsDummy == 0]
        n = len(real)
        q = real[['R1', 'R2', 'R3', 'R4']].to_numpy(float)
        cap = real[['Q_R1', 'Q_R2', 'Q_R3', 'Q_R4']].to_numpy(float)[0]
        arcs = sum((len(str(s).split()) for s in a.Successors.dropna()))
        dur = real.Duration.to_numpy()
        ts = awg.get_group((ds, inst)).TS_real.sum()
        horizon = int(a.EFT.max())
        load = np.zeros((horizon, 4))
        for es, ef, dem in zip(real.EST, real.EFT, q):
            load[es:ef] += dem
        peak = load.max(axis=0)
        qmax = q.max(axis=0)
        gap = peak - qmax
        rs = np.divide(cap - qmax, gap, out=np.full(4, np.nan), where=gap > 0)
        f = dict(Dataset=ds, Instance=inst, N_activities=n, PrecedenceArcs_all=arcs, NetworkComplexity_arcs_per_node=arcs / (n + 2), OrderStrength_real=2 * ts / (n * (n - 1)), DurationMean=dur.mean(), DurationSD=dur.std(), DurationMin=dur.min(), DurationMax=dur.max(), ResourceFactor_observed=(q > 0).mean(), DemandMean=q.mean(), DemandSD=q.std(), DemandMax=q.max(), DemandCapacityMean=(q / cap).mean(), DemandCapacityMax=(q / cap).max(), CriticalActivityFraction=(real.TotalFloat == 0).mean(), CPM_check=horizon)
        for j in range(4):
            f.update({f'Capacity_R{j + 1}': cap[j], f'ResourceStrengthObserved_R{j + 1}': rs[j]})
        feats.append(f)
    F = pd.DataFrame(feats)
    D = D.merge(F, on=I, validate='many_to_one')
    assert (D.CPM == D.CPM_check).all()
    D.drop(columns='CPM_check', inplace=True)
    D['InstanceGroup'] = D.Dataset + ':' + D.Instance
    for name, data in [('decomposition_summary', summ), ('relative_local_ranking_summary', ranks), ('rule_decomposition_summary', rules), ('verification_by_weight', errors), ('sample_independent_audit', sample), ('instance_features', feats)]:
        pd.DataFrame(data).to_csv(out / (name + '.csv'), index=False)
    print('Sample audit passed; writing master.', flush=True)
    D.to_csv(out / 'master_schedule_dataset.csv.gz', index=False, compression={'method': 'gzip', 'compresslevel': 3, 'mtime': 0})
    meta = dict(status='completed', instances=1440, schedules=len(D), master_columns=len(D.columns), primary_weights=9, legacy_weights=1, source_archive_sha256=sha(archive), source_cache_sha256=sha(weight_dir / 'displacement_components.csv.gz'), source_scores_sha256=sha(weight_dir / 'schedule_weight_scores.csv.gz'), source_weights_sha256=sha(weight_dir / 'alternative_activity_weights.csv.gz'), max_decomposition_error=max((x['MaxDecompositionError'] for x in errors)), max_relative_error=max((x['MaxRelativeError'] for x in errors)), independent_sample_schedules=78, independent_sample_weight_scores=len(sample), independent_sample_max_error=max((x['MaxAbsError'] for x in sample)), within_instance_relative_order_changes=sum((x['WithinInstanceAbsoluteRelativeOrderingChanged'] for x in ranks)), python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, elapsed_seconds=time.perf_counter() - t, notes='All cached metrics checked algebraically; direct recalculation limited to first instance; weighting calculation full activity verification reused. Shares undefined for zero WDS. No new scheduling/path calculations. Observed resource strength is not nominal generator parameter.')
    (out / 'manifest.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)

def evaluate_displacement(archive, results):
    """Compute all path factors, alternative weights and delay descriptors."""
    results = Path(results)
    calculate_path_weights(archive, results / 'path_weights')
    evaluate_weights(archive, results / 'path_weights', results / 'weights')
    assemble_dataset(archive, results / 'weights', results / 'displacement')


def evaluate_example(instance, rule='LFT', scheme='SSGS'):
    """Compact worked example of the main equations for one feasible schedule."""
    from scheduling import parse_psplib_sm, context, schedule, verify_schedule

    data = parse_psplib_sm(instance)
    ctx = context(data)
    n_all, successors, resources, capacity, demand, duration, source, sink = data
    real = list(range(source + 1, sink))
    n = len(real)
    # Equations (6)–(8): count distinct real predecessor segments.
    counts, dummy_counts, _ = dp(successors, n)
    coefficient = np.array([1 / (n * math.comb(n - 1, k)) for k in range(n)])
    a = np.array([counts[j][:n] for j in real], dtype=float) @ coefficient
    legacy = a + np.array([dummy_counts[j][:n] for j in real], dtype=float) @ coefficient
    # Equation (7) and Table 2: fixed real-activity weights.
    q = np.array([[demand[j][r] for r in resources] for j in real], dtype=float)
    Q = np.array([capacity[r] for r in resources], dtype=float)
    rd = q.sum(axis=1)
    cnrd = (q / Q).sum(axis=1)
    d = np.array([duration[j] for j in real])
    tf = np.array([ctx['lst'][j] - ctx['est'][j] for j in real])
    reach = {}
    for j in reversed(ctx['jobs']):
        reach[j] = set(successors[j])
        for h in successors[j]:
            reach[j].update(reach[h])
    net = np.array([1 + len(reach[j] - {source, sink}) for j in real])
    raw = {
        'UNI': np.ones(n), 'RD': rd, 'NET': net, 'PWDS': a * rd,
        'RWC': d * rd, 'CNRD': cnrd, 'TF': 1 / (1 + tf),
        'RN': net * rd, 'PCN': a * cnrd, 'Legacy': legacy * rd,
    }
    start, finish, makespan, _ = schedule(data, ctx, rule, scheme)
    verify_schedule(data, start, finish, makespan)
    # Equations (9), (11), (12): displacement and decomposition.
    est = np.array([ctx['est'][j] for j in real])
    ready = np.array([max((finish[h] for h in ctx['pred'][j]), default=0) for j in real])
    starts = np.array([start[j] for j in real])
    delta, prop, local = starts - est, ready - est, starts - ready
    assert np.array_equal(delta, prop + local)
    assert min(delta.min(), prop.min(), local.min()) >= 0
    cpm = ctx['eft'][sink]
    scores = {}
    for name, weight in raw.items():
        assert weight.sum() > 0
        p = weight / weight.sum()
        contribution = p * delta
        wds = float(contribution.sum())
        # Equations (10), (13)–(15): score, relative score and concentration.
        scores[name] = dict(
            WDS=wds, propagated=float(p @ prop), local=float(p @ local),
            RWDS_percent=100 * wds / cpm,
            max_contribution=float(contribution.max()),
            critical_share=float(contribution[tf == 0].sum() / wds) if wds > 1e-12 else None,
            top10_share=float(np.sort(contribution)[-math.ceil(.1*n):].sum() / wds) if wds > 1e-12 else None,
        )
    return dict(instance=Path(instance).stem, scheme=scheme, rule=rule,
                makespan=int(makespan), CPM=int(cpm), scores=scores,
                activities=[dict(activity=j, EST=int(est[k]), start=int(starts[k]),
                                 displacement=int(delta[k]), path_factor=float(a[k]),
                                 PWDS_weight=float(raw['PWDS'][k]),
                                 PWDS_contribution=float(raw['PWDS'][k] / raw['PWDS'].sum() * delta[k]))
                            for k, j in enumerate(real)])
