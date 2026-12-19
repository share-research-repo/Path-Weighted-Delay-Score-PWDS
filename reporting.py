"""Export seven manuscript tables, supplementary CSV groups S1–S3, and numerical figures 2–4.
The conceptual workflow (Figure 1) is prepared separately."""

from pathlib import Path
import pandas as pd
import numpy as np
import json, hashlib, shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def export_results(data_dir, results):
    """Generate manuscript-ready numerical tables and figures."""
    P = Path(results)
    O = P / 'publication'
    O.mkdir(exist_ok=True)
    F = O / 'Figures'
    F.mkdir(exist_ok=True)
    S = O / 'Supplementary_tables'
    S.mkdir(exist_ok=True)
    T = O / 'Main_tables_CSV'
    T.mkdir(exist_ok=True)

    def read(f):
        return pd.read_csv(P / f)

    def fmt(x, n=3):
        return 'NA' if pd.isna(x) else f'{x:.{n}f}'

    def pc(x, n=2):
        return fmt(x * 100, n)

    def ci(x, l, h, n=3):
        return f'{fmt(x, n)} [{fmt(l, n)}, {fmt(h, n)}]'

    def sort(d):
        return d.assign(_s=d.Scheme.map({'SSGS': 0, 'PSGS': 1, 'Both': 2})).sort_values(['Dataset', '_s']).drop(columns='_s')
    W = ['UNI', 'RD', 'NET', 'PWDS', 'RWC', 'CNRD', 'TF', 'RN', 'PCN', 'Legacy']
    w = read('weights/weight_summary.csv')
    cmp = read('weights/overall_comparison_summary.csv')
    dec = read('displacement/decomposition_summary.csv')
    rel = read('displacement/relative_local_ranking_summary.csv')
    rank = read('ranking/rank_summary.csv')
    agg = read('ranking/aggregate_ranking_comparison.csv')
    pairs = read('ranking/pair_summary.csv')
    model = read('regression/model_summary.csv')
    mr = read('ranking/mean_rule_ranks.csv')
    prof = read('ranking/worked_example_activity_profiles.csv')
    ard = read('verified_ARD.csv')
    rule = read('weights/rule_weighted_delay_summary.csv')
    refs = pd.read_csv(Path(data_dir) / 'reference_makespans.csv')
    defs = read('schedules/priority_rule_definitions.csv')
    h = hashlib.sha256((P / 'displacement/master_schedule_dataset.csv.gz').read_bytes()).hexdigest()
    assert all((json.loads((P / f'{folder}/manifest.json').read_text())['master_sha256'] == h for folder in ['ranking', 'regression']))
    assert len(ard) == 234 and len(defs) == 39 and (len(model) == 50)
    main = []

    def tab(i, caption, cols, rows, note):
        df = pd.DataFrame(rows, columns=cols)
        df.to_csv(T / f'Table_{i}.csv', index=False)
        main.append(f"Table {i}. {caption}\n{note}")
    rows = []
    for d, n in [('J30', 30), ('J60', 60), ('J90', 90)]:
        a = refs[refs.Dataset == d]
        opt = int((a.Status == 'optimal').sum())
        rows.append([d, n, len(a), opt, len(a) - opt, 4, 39, 37440])
    assert sum((r[3] for r in rows)) == 1237
    rows.append(['Total', '', 1440, 1237, 203, 4, 39, 112320])
    tab(1, 'Benchmark composition and reference makespan status', ['Dataset', 'Real activities per instance', 'Instances', 'Proven optimum', 'Best-known UB only', 'Resource types', 'Configurations', 'Evaluations'], rows, 'Two SGS variants per instance. UB = upper bound. Reference status is based on the supplied PSPLIB snapshot.')
    names = ['Uniform', 'Resource demand', 'Network', 'Path-adjusted demand', 'Resource work content', 'Capacity-normalized demand', 'Total float', 'Resource-network', 'Path-adjusted capacity demand', 'Original dummy-inclusive path weighting']
    form = ['1', 'Σ q_jr', '1 + TS_j', 'a_j Σ q_jr', 'd_j Σ q_jr', 'Σ (q_jr/Q_r)', '1/(1 + TF_j)', '(1 + TS_j) Σ q_jr', 'a_j Σ (q_jr/Q_r)', 'a_j(legacy) Σ q_jr']
    tab(2, 'Activity-weighting specifications', ['Code', 'Mechanism', 'Unnormalized weight', 'Role'], [[x, n, f, 'Sensitivity' if x == 'Legacy' else 'Primary'] for x, n, f in zip(W, names, form)], 'Normalize over real activities. q = renewable demand; Q = capacity; d = duration; TS = distinct real transitive successors; TF = total float (benchmark time units); a = path factor. Instance indices suppressed. RD in weighting labels means resource demand, not relative makespan deviation.')
    rr = rank.query("Mode=='all_rules' and Weight=='PWDS'")
    rows = []
    for r in sort(agg.query("Weight=='PWDS'")).itertuples():
        a = ard.query('Dataset==@r.Dataset and Scheme==@r.Scheme')
        b = rule.query('Dataset==@r.Dataset and Scheme==@r.Scheme')
        c = rr.query('Dataset==@r.Dataset and Scheme==@r.Scheme').iloc[0]
        rows.append([r.Dataset, r.Scheme, r.ARDLeaders.replace(';', ', ') + ' (' + fmt(a.ARD_percent.min()) + ')', r.WDSLeaders.replace(';', ', ') + ' (' + fmt(b.WDS_PWDS.min()) + ')', fmt(r.RhoRankOfMeans, 4), fmt(r.RhoMeanWithinRanks, 4), int(c.Defined), ci(c.MedianRho, c.RhoMedianCI_low, c.RhoMedianCI_high, 4), pc(c.ChangedRate)])
    tab(3, 'Leading configurations and ranking agreement', ['Dataset', 'SGS', 'Min. ARD rule (%)', 'Min. PWDS rule (time)', 'ρ: rank of means', 'ρ: mean ranks', 'Defined n', 'Median within-instance ρ [95% CI]', 'Changed best sets (%)'], rows, '480 instances per setting. ARD = average relative deviation; PWDS = Path-Weighted Delay Score. Tied leaders retained. Undefined correlations excluded from correlation summaries only. CI = project-cluster bootstrap. Full rankings and effect sizes: supporting research data.')
    rows = []
    for x in W:
        a = w[w.Weighting == x].set_index('Dataset')
        c = cmp.query("Comparator=='RD' and Weighting==@x")
        r = rank.query("Dataset=='All' and Mode=='all_rules' and Weight==@x").iloc[0]
        rows.append([x, *[fmt(a.loc[d, 'MedianWeightSpearman_from_RD'], 4) for d in ['J30', 'J60', 'J90']], '1.0000–1.0000' if x == 'RD' else f'{fmt(c.iloc[0].lo, 4)}–{fmt(c.iloc[0].hi, 4)}', '0.00' if x == 'RD' else fmt(c.iloc[0].changed_pct, 2), fmt(r.MedianRho, 4), pc(r.ChangedRate)])
    tab(4, 'Comparative differentiation under alternative weighting', ['Weight', 'Activity ρ J30', 'Activity ρ J60', 'Activity ρ J90', 'Aggregate ρ vs demand WDS', 'Best sets changed vs demand (%)', 'Median ρ vs makespan', 'Best sets changed vs makespan (%)'], rows, 'Activity correlations compare weights with resource demand; uniform weights are constant (NA). Aggregate ρ is the range across six settings of rank correlations of mean scores. Best sets use 2,880 instance–SGS groups. Legacy is a sensitivity comparator.')
    rows = []
    for r in sort(dec.query("Weighting=='PWDS'")).itertuples():
        a = rel.query('Dataset==@r.Dataset and Scheme==@r.Scheme and Weighting=="PWDS"').iloc[0]
        rows.append([r.Dataset, r.Scheme, fmt(r.MeanAbsolute), fmt(r.MeanPropagated), fmt(r.MeanLocal), pc(r.PooledLocalShare), fmt(r.MeanRelative), fmt(a.AggregateRhoAbsoluteRelative, 4), pc(r.MedianCriticalShare), pc(r.MedianTop10Share)])
    tab(5, 'PWDS decomposition, relative scores and concentration', ['Dataset', 'SGS', 'Mean PWDS', 'Propagated', 'Local', 'Local share (%)', 'Relative (%)', 'ρ absolute vs relative', 'Median critical share (%)', 'Median top-10% (%)'], rows, 'Absolute scores in time units; relative scores normalized by CPM duration. Pooled local share = sum of local scores / sum of total scores. Contribution shares are conditional on positive displacement. Independent rounding may affect sums.')
    rows = []
    for cls, label in [('exact', 'Identical'), ('near_1pct_nonexact', '>0–1%'), ('near_2pct_nonexact', '>0–2%')]:
        for x in ['UNI', 'RD', 'PWDS']:
            r = pairs.query('Dataset=="All" and PairClass==@cls and Weight==@x').iloc[0]
            rows.append([label, x, int(r.GroupsWithPairs), int(r.Pairs), int(r.DifferentScorePairs), pc(r.DifferentScoreRate), fmt(r.PairWeightedMeanAbsGap), fmt(r.MedianGroupMaxAbsGap)])
    tab(6, 'Displacement differences among distinct schedules with comparable makespans', ['Makespan difference', 'Weight', 'Groups with pairs', 'Distinct pairs', 'Different scores', 'Different (%)', 'Mean absolute gap', 'Median group max gap'], rows, 'Pairs are distinct activity schedules within a project–SGS group. Near-equal difference = |C1−C2|/min(C1,C2), excluding exact ties. Pair counts are descriptive, not independent observations. Gaps in benchmark time units.')
    rows = []
    for spec in ['B1', 'B2', 'B3'] + ['B3+' + x for x in W if x != 'UNI']:
        a = model.query('Scope=="all" and Spec==@spec').set_index('Model')
        row = [spec]
        for m in ['Ridge', 'HistGBT']:
            r = a.loc[m]
            row += [f'{fmt(r.MAE_mean, 4)} ± {fmt(r.MAE_sd, 4)}', f'{fmt(r.RMSE_mean)} ± {fmt(r.RMSE_sd)}', f'{fmt(r.R2_mean, 4)} ± {fmt(r.R2_sd, 4)}']
        rows.append(row)
    tab(7, 'Held-out retrospective regression performance', ['Specification', 'Ridge MAE', 'Ridge RMSE', 'Ridge R²', 'HistGBT MAE', 'HistGBT RMSE', 'HistGBT R²'], rows, 'Mean ± SD across five project-grouped held-out folds. MAE and RMSE in percentage points of relative makespan deviation. B1: project/rule/SGS descriptors; B2: B1 + mean displacement; B3: B2 + SD and maximum. HistGBT: histogram gradient boosting. Inference, interactions and robustness: supporting research data.')
    for name, path in {'S1_priority_rules': 'schedules/priority_rule_definitions.csv', 'S2_ARD': 'verified_ARD.csv', 'S2_weighted_scores': 'weights/rule_weighted_delay_summary.csv', 'S3_benchmark': 'external_benchmark.csv', 'S3_unique_schedules': 'unique_schedules.csv'}.items():
        shutil.copyfile(P / path, S / (name + '.csv'))
    (O / 'Table_notes.txt').write_text('\n\n'.join(main), encoding='utf-8')
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    blue = '#285c84'
    orange = '#b76c27'
    green = '#28786f'
    grey = '#555555'

    def save(fig, name):
        for ext, kw in [('pdf', {}), ('tiff', {'dpi': 600, 'pil_kwargs': {'compression': 'tiff_lzw'}}), ('png', {'dpi': 160})]:
            fig.savefig(F / (name + '.' + ext), bbox_inches='tight', facecolor='white', **kw)
        plt.close(fig)
    fig, axs = plt.subplots(3, 2, figsize=(7.3, 9), sharex=True, sharey=True, layout='constrained')
    for i, (ds, sg) in enumerate([(d, g) for d in ['J30', 'J60', 'J90'] for g in ['SSGS', 'PSGS']]):
        ax = axs.flat[i]
        a = mr.query('Dataset==@ds and Scheme==@sg and Weight=="PWDS"')
        v = agg.query('Dataset==@ds and Scheme==@sg and Weight=="PWDS"').iloc[0]
        ax.plot([1, 39], [1, 39], ls='--', color='#999999', lw=0.8)
        ax.scatter(a.MeanRDRank, a.MeanWDSRank, s=18, c=blue, alpha=0.7, edgecolor='white', lw=0.3)
        ax.set(xlim=(0, 40), ylim=(0, 40), title=f'({chr(97 + i)}) {ds} / {sg}', xticks=[5, 15, 25, 35], yticks=[5, 15, 25, 35])
        ax.text(0.04, 0.92, f'ρ = {v.RhoMeanWithinRanks:.3f}', transform=ax.transAxes, va='top')
        for nm, mark in [('LFT', '^'), ('LST', 's'), ('RSM-A', 'D'), ('MTS', 'o')]:
            a1 = a[a.Rule == nm]
            ax.scatter(a1.MeanRDRank, a1.MeanWDSRank, s=38, facecolors='none', edgecolors=orange, marker=mark, lw=1.2)
    fig.supxlabel('Mean within-instance RD rank')
    fig.supylabel('Mean within-instance PWDS rank')
    save(fig, 'Fig_2_mean_rank_agreement')
    q = sort(dec.query("Weighting=='PWDS'"))
    x = np.arange(6)
    labs = [f'{r.Dataset}\n{r.Scheme}' for r in q.itertuples()]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    ax[0].bar(x, 100 * (1 - q.PooledLocalShare), color=blue, label='Propagated')
    ax[0].bar(x, 100 * q.PooledLocalShare, bottom=100 * (1 - q.PooledLocalShare), color=orange, label='Local waiting')
    ax[0].set(title='(a) Pooled displacement components', ylabel='Share (%)', xticks=x, xticklabels=labs, ylim=(0, 114))
    ax[0].legend(frameon=False, loc='upper center', ncol=2, fontsize=8)
    ax[1].bar(x - 0.18, 100 * q.MedianCriticalShare, 0.36, color=green, label='Critical activities')
    ax[1].bar(x + 0.18, 100 * q.MedianTop10Share, 0.36, color=blue, label='Top 10%')
    ax[1].set(title='(b) Contribution concentration', ylabel='Median share (%)', xticks=x, xticklabels=labs, ylim=(0, 47))
    ax[1].legend(frameon=False, loc='upper center', ncol=2, fontsize=8)
    save(fig, 'Fig_3_decomposition_concentration')
    for sg, name in [('SSGS', 'Fig_4_worked_example')]:
        a = prof[prof.Scheme == sg]
        lo = a[a.Role == 'lower'].sort_values('Activity')
        hi = a[a.Role == 'higher'].sort_values('Activity')
        fig, ax = plt.subplots(1, 2, figsize=(8.8, 7), sharey=True, gridspec_kw={'width_ratios': [1.55, 1]}, layout='constrained')
        y = np.arange(len(lo))
        for t, off, col in [(lo, -0.18, blue), (hi, 0.18, orange)]:
            ax[0].barh(y + off, t.Finish - t.Start, left=t.Start, height=0.32, color=col, label=t.Rule.iloc[0])
            ax[1].barh(y + off, t.ContributionPWDS, height=0.32, color=col)
        ax[0].set(yticks=y, yticklabels=lo.Activity, xlabel='Benchmark time', ylabel='Activity ID', title='(a) Realized schedules')
        ax[0].invert_yaxis()
        ax[0].legend(frameon=False, loc='upper right')
        ax[1].set(xlabel='Normalized PWDS contribution', title='(b) Activity contributions')
        ax[0].grid(axis='x', alpha=0.16)
        ax[1].grid(axis='x', alpha=0.16)
        fig.suptitle(f'{lo.Instance.iloc[0]} / {sg}: equal makespan, different displacement', fontsize=10)
        save(fig, name)
