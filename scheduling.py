"""PSPLIB input, CPM, 39 priority rules, SSGS/PSGS and independent feasibility checks.
All activities, capacities and rule definitions are fixed by project instance."""

import csv, gzip, json, math, random, re, time, sys, zipfile, hashlib, platform, tempfile
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np

def parse_psplib_sm(filepath):
    """Read a single-mode PSPLIB network, durations, demands and capacities."""
    with open(filepath, 'r') as fh:
        content = fh.read()
    content = re.sub('\\b([RNDrnd])\\s+(\\d+)\\b', lambda m: m.group(1).upper() + m.group(2), content)
    lines = content.splitlines()

    def find_section(keyword):
        kw = keyword.lower().replace(' ', '')
        for i, ln in enumerate(lines):
            if kw in ln.lower().replace(' ', ''):
                return i
        return -1
    idx_jobs = find_section('jobs(incl.')
    idx_prec = find_section('PRECEDENCERELATIONS')
    idx_req = find_section('REQUESTS/DURATIONS')
    idx_ra = find_section('RESOURCEAVAILABILITIES')
    if min(idx_jobs, idx_prec, idx_req, idx_ra) < 0:
        missing = [k for k, v in {'jobs(incl.)': idx_jobs, 'PRECEDENCERELATIONS': idx_prec, 'REQUESTS/DURATIONS': idx_req, 'RESOURCEAVAILABILITIES': idx_ra}.items() if v < 0]
        raise ValueError(f'PSPLIB markers not found: {missing}')
    n_jobs = int(re.search(':\\s*(\\d+)', lines[idx_jobs]).group(1))
    n_res = 0
    for ln in lines[idx_jobs:idx_prec]:
        ll = ln.lower()
        if 'renewable' in ll and 'non' not in ll and ('doubly' not in ll):
            m = re.search(':\\s*(\\d+)', ln)
            if m:
                n_res = int(m.group(1))
                break
    successors = defaultdict(list)
    i = idx_prec + 1
    while i < idx_req and (not re.match('\\s*\\d', lines[i])):
        i += 1
    while i < idx_req:
        ln = lines[i].strip()
        i += 1
        if not ln or set(ln) <= {'-', '*', ' '}:
            continue
        parts = ln.split()
        if not parts[0].isdigit():
            continue
        j = int(parts[0])
        n_succ = int(parts[2])
        successors[j] = [int(parts[3 + k]) for k in range(n_succ)]
    i = idx_req + 1
    while i < idx_ra and 'duration' not in lines[i].lower():
        i += 1
    hdr_tokens = lines[i].split()
    dur_pos = next((k for k, t in enumerate(hdr_tokens) if 'duration' in t.lower()), 2)
    resources = [t for t in hdr_tokens[dur_pos + 1:] if re.match('^[RNDrnd]\\d+$', t)]
    i += 1
    while i < idx_ra and set(lines[i].strip()) <= {'-', ' '}:
        i += 1
    duration = {}
    demand = defaultdict(dict)
    while i < idx_ra:
        ln = lines[i].strip()
        i += 1
        if not ln or set(ln) <= {'-', '*', ' '}:
            break
        parts = ln.split()
        if not parts[0].isdigit():
            continue
        if len(parts) < 3 + len(resources):
            continue
        j = int(parts[0])
        duration[j] = int(parts[2])
        for r, v in zip(resources, parts[3:3 + len(resources)]):
            demand[j][r] = int(v)
    i = idx_ra + 1
    while i < len(lines) and (not re.search('[RNDrnd]\\d+', lines[i])):
        i += 1
    cap_hdr = [t for t in lines[i].split() if re.match('^[RNDrnd]\\d+$', t)]
    cap_vals = lines[i + 1].split()
    capacity = {n: int(v) for n, v in zip(cap_hdr, cap_vals)}
    if n_res and n_res != len(resources):
        raise ValueError(f'Header says {n_res} renewable resources but found {len(resources)} resource columns: {resources}')
    all_jobs = sorted(set(successors.keys()) | set(duration.keys()))
    src, sink = (min(all_jobs), max(all_jobs))
    return (n_jobs, dict(successors), resources, capacity, {j: dict(m) for j, m in demand.items()}, duration, src, sink)

def _build_preds(successors, all_jobs):
    preds = {j: [] for j in all_jobs}
    for u, succs in successors.items():
        for v in succs:
            preds[v].append(u)
    return preds

def _topo_order(preds, successors, all_jobs):
    from collections import deque
    in_deg = {j: len(preds[j]) for j in all_jobs}
    queue = deque((j for j in all_jobs if in_deg[j] == 0))
    order = []
    while queue:
        j = queue.popleft()
        order.append(j)
        for s in successors.get(j, []):
            in_deg[s] -= 1
            if in_deg[s] == 0:
                queue.append(s)
    return order

def cpm_forward(duration, successors, all_jobs):
    """Precedence-only earliest starts and finishes."""
    preds = _build_preds(successors, all_jobs)
    order = _topo_order(preds, successors, all_jobs)
    EST, EFT = ({}, {})
    for j in order:
        EST[j] = max((EFT[p] for p in preds[j]), default=0)
        EFT[j] = EST[j] + duration.get(j, 0)
    return (EST, EFT)

def cpm_backward(duration, successors, all_jobs, T):
    """Latest starts and finishes for the fixed CPM deadline."""
    preds = _build_preds(successors, all_jobs)
    order = _topo_order(preds, successors, all_jobs)
    LFT = {j: T for j in all_jobs}
    LST = {j: T for j in all_jobs}
    for j in reversed(order):
        LFT[j] = min((LST[s] for s in successors.get(j, [])), default=T)
        LST[j] = LFT[j] - duration.get(j, 0)
    return (LST, LFT)

def validate_instance(data, env, expected_n=None):
    n, succ, res, cap, dem, dur, src, sink = data
    jobs = sorted(dur)
    assert len(jobs) == n and set(jobs) == set(succ) == set(dem), 'Incomplete activity data'
    assert set(jobs) == set(range(1, n + 1)), 'Unexpected activity IDs'
    if expected_n is not None:
        assert n == expected_n + 2, 'Wrong dataset size'
    assert len(res) == 4 and len(set(res)) == 4 and all((r.startswith('R') for r in res)) and (set(cap) == set(res)), 'Unexpected resources'
    assert all((cap[r] > 0 for r in res)), 'Nonpositive capacity'
    for j in jobs:
        assert dur[j] >= 0 and set(dem[j]) == set(res), 'Invalid duration/demand columns'
        assert all((0 <= dem[j][r] <= cap[r] for r in res)), 'Invalid demand'
        assert len(succ[j]) == len(set(succ[j])) and set(succ[j]) <= set(jobs) and (j not in succ[j]), 'Invalid arcs'
    pred = env['_build_preds'](succ, jobs)
    assert len(env['_topo_order'](pred, succ, jobs)) == n, 'Graph is cyclic'
    assert [j for j in jobs if not pred[j]] == [src] and [j for j in jobs if not succ[j]] == [sink], 'Invalid source/sink'
    assert dur[src] == dur[sink] == 0 and all((dem[j][r] == 0 for j in (src, sink) for r in res)), 'Invalid dummies'
    est, eft = env['cpm_forward'](dur, succ, jobs)
    lst, lft = env['cpm_backward'](dur, succ, jobs, eft[sink])
    for j in jobs:
        assert est[j] == max((eft[p] for p in pred[j]), default=0)
        assert eft[j] == est[j] + dur[j] and lst[j] == lft[j] - dur[j] and (lst[j] >= est[j])
        assert lft[j] == min((lst[k] for k in succ[j]), default=eft[sink])
    return (jobs, pred, est, eft, lst, lft)

def verify_schedule(data, starts, finishes, makespan):
    """Independently verify the precedence constraints and resource-event profile."""
    n, succ, res, cap, dem, dur, src, sink = data
    assert set(starts) == set(finishes) == set(dur), 'Incomplete schedule'
    assert starts[src] == 0 and makespan == starts[sink] == max(finishes.values()), 'Makespan mismatch'
    for j in dur:
        assert starts[j] >= 0 and int(starts[j]) == starts[j] and (finishes[j] == starts[j] + dur[j]), 'Invalid activity timing'
        assert all((starts[k] >= finishes[j] for k in succ[j])), 'Precedence violation'
    for r in res:
        events = defaultdict(int)
        for j in dur:
            if dur[j] > 0:
                events[starts[j]] += dem[j][r]
                events[finishes[j]] -= dem[j][r]
        use = 0
        for t in sorted(events):
            use += events[t]
            assert 0 <= use <= cap[r], f'Resource violation {r} at {t}'
        assert use == 0
# Rule label, literature label, priority direction, definition, notes.
RULES = [
    ('SPT', 'SPT', 'min', 'd_j', 'Static'),
    ('LPT', 'LPT', 'max', 'd_j', 'Static'),
    ('MIS', 'MIS', 'max', '|S_j|', 'Static'),
    ('MTS', 'MTS', 'max', '|F_j|', 'Static'),
    ('LNRJ', 'LNRJ', 'min', 'Number of activities unrelated by transitive precedence', 'Static'),
    ('GRPW', 'GRPW', 'max', 'd_j + sum(d_h for h in S_j)', 'Immediate successors; Schirmer and Riesenberg (1997)'),
    ('LRPW-All', 'LRPW', 'min', 'd_j + sum(d_h for h in F_j)', 'All-successor variant retained'),
    ('EST', 'EST', 'min', 'EST_j', 'Static'),
    ('EFT', 'EFT', 'min', 'EFT_j', 'Static'),
    ('LST', 'LST', 'min', 'LST_j', 'Static'),
    ('LFT', 'LFT', 'min', 'LFT_j', 'Smallest latest finish first'),
    ('MSLK', 'MSLK', 'min', 'LST_j - EST_j', 'Static slack variant'),
    ('GRD', 'GRD', 'max', 'sum(q_jr)', 'Total demand'),
    ('GRES-Max', 'GRES', 'max', 'max_r(q_jr)', 'Study-specific single-resource maximum; not SRD'),
    ('GRWC', 'GCRWC', 'max', 'd_j * sum(q_jr)', 'Individual work content, not successor cumulative'),
    ('SRWC', 'SCUMRD', 'min', 'd_j * sum(q_jr)', 'Smallest individual resource work content'),
    ('WRUP', 'WRUP', 'max', '0.7*|S_j| + 0.3*sum(q_jr/Q_r)', 'Schirmer and Riesenberg (1997)'),
    ('TRD', 'TRD', 'min', 'sum(q_jr)', 'Static'),
    ('TRS', 'TRS', 'min', 'sum(q_jr/Q_r)', 'Static'),
    ('RSM-A', 'RSM', 'min', 'max(0, max_{h in D, h != j}(b_j+d_j-LST_h))', 'Adapted pairwise RSM: b_j=ready_j (SSGS), t (PSGS); empty pair set gives 0'),
    ('DRD', 'DRD', 'min', 'sum(q_jr / max_{h in D} q_hr)', 'Recomputed over current decision set; 0/0 contributes 0'),
    ('MTSPT', 'MTSPT', 'max', 'sum(d_h for h in F_j)', 'Static'),
    ('LIS', 'LIS', 'min', '|S_j|', 'Static'),
    ('LTS', 'LTS', 'min', '|F_j|', 'Static'),
    ('LPF', 'LPF', 'max', 'd_j + max(LPF_h for h in S_j)', 'Equivalent to LST ordering; empty maximum 0'),
    ('MSL', 'MSL', 'max', '|F_j| / longest downstream path node count including j and sink', 'Original MS/L convention'),
    ('LFS', 'LFS', 'min', '(LFT_j-EFT_j)/max(1,|S_j|)', 'Least float per immediate successor'),
    ('GPOP-A', 'GPOP', 'max', '(GRPW-All_j+1e-6)*(TRS_j+1e-6)*(|S_j|+1e-6)', 'Study-specific composite retained'),
    ('RAN', 'RAN', 'max', 'random.Random(42).random() in ascending activity ID order', 'Fixed random priorities per instance; same seed and assignment for both schemes'),
    ('GRPW-All', 'GPRPW', 'max', 'd_j + sum(d_h for h in F_j)', 'All-successor variant; no proportional claim'),
    ('GRU-W', 'GRU', 'max', 'd_j * sum(q_jr/Q_r)', 'Capacity-normalized work-content variant'),
    ('ROT-A', 'ROT', 'max', 'max_{h in {j} union F_j} sum(q_hr)/max(1,d_h)', 'Downstream maximum; adapted from Morse et al. (1996)'),
    ('ACROS-P', 'ACROS', 'max', 'sum(q_jr/Q_r) + max(ACROS-P_h for h in P_j)', 'Original predecessor-path variant; empty maximum 0'),
    ('ACTRES-P', 'ACTRES', 'max', 'd_j*sum(q_jr/Q_r) + max(ACTRES-P_h for h in P_j)', 'Original predecessor-path variant; empty maximum 0'),
    ('ESTD', 'ESTD', 'min', 'ready_j = max(finish_h for h in P_j)', 'Actual precedence-ready time, not resource-feasible time'),
    ('EFTD', 'EFTD', 'min', 'ready_j + d_j', 'Actual precedence-ready finish estimate'),
    ('MSLD-A', 'MSLD', 'min', 'LST_j - ready_j', 'Fixed CPM deadline; dynamic precedence-ready time; not full partial-network LS recomputation'),
    ('DRS', 'DRS', 'min', 'SSGS: sum(q_jr/Q_r); PSGS: sum(q_jr/RK_r(t))', 'SSGS static proxy; PSGS remaining capacity; 0/0 contributes 0'),
    ('DRC', 'DRC', 'max', 'SSGS: sum(Q_r-q_jr); PSGS: sum(RK_r(t)-q_jr)', 'SSGS static proxy; PSGS dynamic score; same ordering as TRD'),
]
RULE_IDS = [x[0] for x in RULES]
DYNAMIC = {'RSM-A', 'DRD', 'ESTD', 'EFTD', 'MSLD-A', 'DRS', 'DRC'}

def context(data):
    """Prepare fixed instance characteristics and static priority scores."""
    n, succ, res, cap, dem, dur, src, sink = data
    jobs, pred, est, eft, lst, lft = validate_instance(data, globals(), n - 2)
    topo = _topo_order(pred, succ, jobs)
    desc = {}
    depth = {}
    lpf = {}
    rot = {}
    acr = {}
    act = {}
    q = {j: tuple((dem[j][r] for r in res)) for j in jobs}
    Q = tuple((cap[r] for r in res))
    total = {j: sum(q[j]) for j in jobs}
    scarcity = {j: sum((F(x, y) for x, y in zip(q[j], Q))) for j in jobs}
    work = {j: dur[j] * scarcity[j] for j in jobs}
    anc = {}
    for j in reversed(topo):
        desc[j] = set(succ[j]).union(*(desc[h] for h in succ[j]))
        depth[j] = 1 + max((depth[h] for h in succ[j]), default=0)
        lpf[j] = dur[j] + max((lpf[h] for h in succ[j]), default=0)
        rot[j] = max([F(total[j], max(1, dur[j]))] + [rot[h] for h in succ[j]])
    for j in topo:
        anc[j] = set(pred[j]).union(*(anc[h] for h in pred[j]))
        acr[j] = scarcity[j] + max((acr[h] for h in pred[j]), default=0)
        act[j] = work[j] + max((act[h] for h in pred[j]), default=0)
    rng = random.Random(42)
    ran = {j: rng.random() for j in jobs}
    static = {r: {} for r in RULE_IDS if r not in DYNAMIC}
    for j in jobs:
        s = len(succ[j])
        a = len(desc[j])
        d = dur[j]
        gp = d + sum((dur[h] for h in desc[j]))
        tp = gp - d
        vals = {'SPT': -d, 'LPT': d, 'MIS': s, 'MTS': a, 'LNRJ': -(n - 1 - len(anc[j]) - a), 'GRPW': d + sum((dur[h] for h in succ[j])), 'LRPW-All': -gp, 'EST': -est[j], 'EFT': -eft[j], 'LST': -lst[j], 'LFT': -lft[j], 'MSLK': est[j] - lst[j], 'GRD': total[j], 'GRES-Max': max(q[j]), 'GRWC': d * total[j], 'SRWC': -d * total[j], 'WRUP': F(7, 10) * s + F(3, 10) * scarcity[j], 'TRD': -total[j], 'TRS': -scarcity[j], 'MTSPT': tp, 'LIS': -s, 'LTS': -a, 'LPF': lpf[j], 'MSL': F(a, depth[j]), 'LFS': F(eft[j] - lft[j], max(1, s)), 'GPOP-A': (gp + F(1, 1000000)) * (scarcity[j] + F(1, 1000000)) * (s + F(1, 1000000)), 'RAN': ran[j], 'GRPW-All': gp, 'GRU-W': work[j], 'ROT-A': rot[j], 'ACROS-P': acr[j], 'ACTRES-P': act[j]}
        assert set(vals) == set(static)
        for r, v in vals.items():
            static[r][j] = v
    return dict(jobs=jobs, pred=pred, est=est, eft=eft, lst=lst, lft=lft, static=static, q=q, Q=Q)

def dynamic_scores(rule, D, ready, t, remaining_cap, c, dur, scheme):
    """Recalculate candidate priorities using realized scheduling information."""
    q, Q, lst = (c['q'], c['Q'], c['lst'])
    if rule == 'ESTD':
        return {j: -ready[j] for j in D}
    if rule == 'EFTD':
        return {j: -ready[j] - dur[j] for j in D}
    if rule == 'MSLD-A':
        return {j: ready[j] - lst[j] for j in D}
    if rule == 'DRD':
        m = [max((q[j][r] for j in D)) for r in range(len(Q))]
        return {j: -sum((F(x, y) for x, y in zip(q[j], m) if y)) for j in D}
    if rule == 'DRS':
        cap = Q if scheme == 'SSGS' else remaining_cap
        assert all((x <= y for j in D for x, y in zip(q[j], cap)))
        return {j: -sum((F(x, y) for x, y in zip(q[j], cap) if y)) for j in D}
    if rule == 'DRC':
        cap = Q if scheme == 'SSGS' else remaining_cap
        return {j: sum((y - x for x, y in zip(q[j], cap))) for j in D}
    if rule == 'RSM-A':
        return {j: -max([0] + [(ready[j] if scheme == 'SSGS' else t) + dur[j] - lst[h] for h in D if h != j]) for j in D}
    raise ValueError(rule)

def schedule(data, c, rule, scheme):
    """Generate a resource-feasible SSGS or PSGS schedule."""
    n, succ, res, cap, dem, dur, src, sink = data
    pred = c['pred']
    jobs = c['jobs']
    Q = c['Q']
    q = c['q']
    horizon = sum(dur.values())
    usage = [[0] * len(Q) for _ in range(horizon + 1)]
    starts = {src: 0}
    finishes = {src: 0}
    remaining = set(jobs) - {src}
    t = 0
    seq = [src]

    def fits(j, s):
        return all((all((x + y <= z for x, y, z in zip(usage[u], q[j], Q))) for u in range(s, s + dur[j])))
    while remaining:
        if scheme == 'SSGS':
            D = [j for j in remaining if all((h in finishes for h in pred[j]))]
            rk = Q
        else:
            rk = tuple((y - x for x, y in zip(usage[t], Q)))
            D = [j for j in remaining if all((finishes.get(h, math.inf) <= t for h in pred[j])) and (dur[j] == 0 or all((x <= y for x, y in zip(q[j], rk))))]
        if not D:
            if scheme == 'SSGS':
                raise AssertionError('No serial candidate')
            nxt = min((v for v in finishes.values() if v > t), default=None)
            assert nxt is not None, 'No feasible event'
            t = nxt
            continue
        ready = {j: max((finishes[h] for h in pred[j]), default=0) for j in D}
        score = dynamic_scores(rule, D, ready, t, rk, c, dur, scheme) if rule in DYNAMIC else c['static'][rule]
        j = min(D, key=lambda h: (-score[h], h))
        if scheme == 'SSGS':
            s = ready[j]
            while s + dur[j] <= horizon and (not fits(j, s)):
                s += 1
            assert s + dur[j] <= horizon
        else:
            s = t
            assert fits(j, s)
        starts[j] = s
        finishes[j] = s + dur[j]
        remaining.remove(j)
        seq.append(j)
        for u in range(s, finishes[j]):
            for r, x in enumerate(q[j]):
                usage[u][r] += x
    return (starts, finishes, starts[sink], seq)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def generate_schedules(root, out, full=True):
    """Generate the full PSPLIB experiment (or the nine-instance smoke test)."""
    if not __debug__:
        raise RuntimeError('Do not disable verification assertions.')
    root, out = (Path(root), Path(out))
    out.mkdir(parents=True, exist_ok=False)
    refpath = root / 'reference_makespans.csv'
    refs = {}
    with refpath.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            k = row['Instance'].upper()
            assert k not in refs
            refs[k] = row
    assert len(refs) == 1440 and len(RULES) == len(set(RULE_IDS)) == 39
    manifest = {'status': 'incomplete', 'mode': 'full' if full else 'pilot', 'seed': 42, 'rule_count': 39, 'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'reference_sha256': sha(refpath), 'archives': {}, 'schedules': 0}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (out / 'priority_rule_definitions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['Rule', 'OriginalRule', 'Direction', 'Definition', 'Notes'])
        w.writerows(RULES)
    fields = ['Dataset', 'Instance', 'Scheme', 'Rule', 'OriginalRule', 'Makespan', 'CPM', 'ReferenceMakespan', 'ReferenceStatus', 'RD_percent', 'RD_CPM_percent', 'RuntimeSec', 'Feasible', 'ScheduleID']
    af = ['Dataset', 'Instance', 'Scheme', 'Rule', 'Activity', 'Start', 'Finish', 'SequencePosition', 'IsDummy']
    stf = ['Dataset', 'Instance', 'Activity', 'Duration', 'Successors', 'R1', 'R2', 'R3', 'R4', 'Q_R1', 'Q_R2', 'Q_R3', 'Q_R4', 'EST', 'EFT', 'LST', 'LFT', 'TotalFloat', 'IsDummy']
    rows = 0
    activities = 0
    aggregates = defaultdict(list)
    allids = set()
    selected = []
    with (out / 'schedule_metrics.csv').open('w', newline='') as sf, gzip.open(out / 'activity_times.csv.gz', 'wt', newline='', compresslevel=3) as afile, (out / 'instance_activities.csv').open('w', newline='') as stfile:
        sw, aw, st = (csv.writer(sf), csv.writer(afile), csv.writer(stfile))
        sw.writerow(fields)
        aw.writerow(af)
        st.writerow(stf)
        for size in (30, 60, 90):
            archive = root / f'j{size}_sm_dataset.zip'
            manifest['archives'][archive.name] = sha(archive)
            with zipfile.ZipFile(archive) as z:
                members = {}
                for name in z.namelist():
                    p = Path(name)
                    m = re.fullmatch(f'j{size}(\\d+)_(\\d+)\\.sm', p.name, re.I)
                    if m:
                        k = tuple(map(int, m.groups()))
                        assert k not in members
                        members[k] = name
                assert set(members) == {(p, i) for p in range(1, 49) for i in range(1, 11)}, f'Incomplete J{size} archive'
                ids = {Path(name).stem.upper() for name in members.values()}
                assert ids <= set(refs)
                allids |= ids
                keys = sorted(members) if full else [(1, 1), (9, 1), (48, 1)]
                with tempfile.TemporaryDirectory() as td:
                    for k in keys:
                        name = members[k]
                        p = Path(td) / Path(name).name
                        p.write_bytes(z.read(name))
                        iid = p.stem.upper()
                        dataset = f'J{size}'
                        selected.append(iid)
                        data = parse_psplib_sm(p)
                        n, succ, res, cap, dem, dur, src, sink = data
                        assert n == size + 2
                        c = context(data)
                        jobs = c['jobs']
                        est, eft, lst, lft = (c[x] for x in ('est', 'eft', 'lst', 'lft'))
                        ref = refs[iid]
                        refm = int(float(ref['ReferenceMakespan']))
                        status = ref['Status']
                        assert status in ('optimal', 'best_known')
                        assert refm >= eft[sink] and refm > 0
                        if ref.get('CPM'):
                            assert int(float(ref['CPM'])) == eft[sink]
                        for j in jobs:
                            st.writerow([dataset, iid, j, dur[j], ' '.join(map(str, succ[j])), *[dem[j][r] for r in ('R1', 'R2', 'R3', 'R4')], *[cap[r] for r in ('R1', 'R2', 'R3', 'R4')], est[j], eft[j], lst[j], lft[j], lst[j] - est[j], int(j in (src, sink))])
                        for scheme in ('SSGS', 'PSGS'):
                            signatures = {}
                            for rule, old, *_ in RULES:
                                t0 = time.perf_counter()
                                starts, finishes, m, seq = schedule(data, c, rule, scheme)
                                dt = time.perf_counter() - t0
                                verify_schedule(data, starts, finishes, m)
                                assert m >= eft[sink]
                                assert status != 'optimal' or m >= refm
                                if ref.get('LowerBound'):
                                    assert m >= int(float(ref['LowerBound']))
                                rd = 100 * (m - refm) / refm
                                rd_cpm = 100 * (m - eft[sink]) / eft[sink]
                                sid = hashlib.sha256(','.join((str(starts[j]) for j in jobs)).encode()).hexdigest()
                                signatures[rule] = sid
                                sw.writerow([dataset, iid, scheme, rule, old, m, eft[sink], refm, status, rd, rd_cpm, dt, 1, sid])
                                aggregates[dataset, scheme, rule].append((rd, rd_cpm, m))
                                pos = {j: i for i, j in enumerate(seq)}
                                aw.writerows(((dataset, iid, scheme, rule, j, starts[j], finishes[j], pos[j], int(j in (src, sink))) for j in jobs))
                                rows += 1
                                activities += n
                            assert signatures['LST'] == signatures['LPF'] and signatures['TRD'] == signatures['DRC']
                            if scheme == 'SSGS':
                                assert signatures['TRS'] == signatures['DRS']
                        print(iid, 'verified', flush=True)
    assert allids == set(refs) and rows == len(selected) * 78
    with (out / 'ARD_summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Dataset', 'Scheme', 'Rule', 'Instances', 'ARD_percent', 'ARD_CPM_percent', 'MeanMakespan'])
        for key, values in sorted(aggregates.items()):
            w.writerow([*key, len(values), *[sum((x[i] for x in values)) / len(values) for i in range(3)]])
    manifest.update(status='completed', instances=len(selected), instance_ids=selected, schedules=rows, activity_rows_including_dummies=activities, all_schedules_feasible=True, code_sha256=sha(Path(__file__)))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
import pandas as pd

def verify_experiment(data_dir, p, root):
    """Independently audit all schedules and compare published aggregate makespans."""
    data_dir, p, root = map(Path, (data_dir, p, root))
    m = json.loads((p / 'manifest.json').read_text())
    s = pd.read_csv(p / 'schedule_metrics.csv')
    a = pd.read_csv(p / 'instance_activities.csv')
    r = pd.read_csv(data_dir / 'reference_makespans.csv')
    u = pd.read_csv(p / 'ARD_summary.csv')
    rules = pd.read_csv(p / 'priority_rule_definitions.csv')
    keys = ['Dataset', 'Instance', 'Scheme', 'Rule']
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    assert sha(Path(__file__)) == m['code_sha256']
    assert sha(data_dir / 'reference_makespans.csv') == m['reference_sha256']
    assert all((sha(data_dir / k) == v for k, v in m['archives'].items()))
    assert len(s) == 112320 and len(a) == 89280 and (len(r) == 1440) and (len(u) == 234) and (len(rules) == 39)
    assert not s.duplicated(keys).any() and (not a.duplicated(['Dataset', 'Instance', 'Activity']).any())
    assert set(s.Instance) == set(r.Instance) == set(a.Instance) == set(m['instance_ids'])
    assert set(s.Rule) == set(rules.Rule)
    assert s.groupby(['Dataset', 'Instance', 'Scheme']).size().eq(39).all()
    assert set(s.Scheme) == {'SSGS', 'PSGS'}
    assert (s.Feasible == 1).all()
    z = s.merge(r, on=['Dataset', 'Instance'], suffixes=('', '_ref'), validate='many_to_one')
    assert (z.ReferenceMakespan == z.ReferenceMakespan_ref).all() and (z.ReferenceStatus == z.Status).all() and (z.CPM == z.CPM_ref).all()
    assert np.allclose(z.RD_percent, 100 * (z.Makespan - z.ReferenceMakespan) / z.ReferenceMakespan, atol=1e-10, rtol=0)
    assert np.allclose(z.RD_CPM_percent, 100 * (z.Makespan - z.CPM) / z.CPM, atol=1e-10, rtol=0)
    assert ((z.Makespan >= z.LowerBound) | z.LowerBound.isna()).all()
    assert (z.loc[z.Status == 'optimal', 'RD_percent'] >= 0).all()
    v = s.groupby(['Dataset', 'Scheme', 'Rule']).agg(Instances=('Instance', 'size'), ARD_percent=('RD_percent', 'mean'), ARD_CPM_percent=('RD_CPM_percent', 'mean'), MeanMakespan=('Makespan', 'mean')).reset_index()
    w = v.merge(u, on=['Dataset', 'Scheme', 'Rule'], suffixes=('', '_reported'), validate='one_to_one')
    assert len(w) == 234
    assert all((np.allclose(w[c], w[c + '_reported'], rtol=0, atol=1e-10) for c in ['Instances', 'ARD_percent', 'ARD_CPM_percent', 'MeanMakespan']))
    print('metadata, metrics, hashes, RD/ARD passed', flush=True)
    ag = {k: g.sort_values('Activity') for k, g in a.groupby(['Dataset', 'Instance'], sort=False)}
    sg = {k: g for k, g in s.groupby(['Dataset', 'Instance'], sort=False)}
    nrows = 0
    nsched = 0
    unique = []
    with gzip.open(p / 'activity_times.csv.gz', 'rt') as f:
        reader = csv.reader(f)
        assert next(reader) == ['Dataset', 'Instance', 'Scheme', 'Rule', 'Activity', 'Start', 'Finish', 'SequencePosition', 'IsDummy']
        for key, g in sg.items():
            A = ag[key]
            n = len(A)
            assert n == int(key[0][1:]) + 2
            assert len(g) == 78
            dur = A.Duration.to_numpy()
            q = A[['R1', 'R2', 'R3', 'R4']].to_numpy()
            cap = A[['Q_R1', 'Q_R2', 'Q_R3', 'Q_R4']].to_numpy()
            assert (cap == cap[0]).all()
            assert (q >= 0).all() and (q <= cap).all()
            assert np.array_equal(A.Activity, np.arange(1, n + 1))
            assert np.array_equal(A.IsDummy, np.r_[1, np.zeros(n - 2, dtype=int), 1])
            edges = [(j, int(k) - 1) for j, val in enumerate(A.Successors) if pd.notna(val) for k in str(val).split()]
            e1, e2 = np.array(edges).T
            est = A.EST.to_numpy()
            eft = A.EFT.to_numpy()
            lst = A.LST.to_numpy()
            lft = A.LFT.to_numpy()
            assert np.array_equal(eft, est + dur) and np.array_equal(lft, lst + dur) and np.array_equal(lst - est, A.TotalFloat)
            ep = np.zeros(n, dtype=int)
            np.maximum.at(ep, e2, eft[e1])
            lp = np.full(n, eft[-1])
            np.minimum.at(lp, e1, lst[e2])
            assert np.array_equal(ep, est) and np.array_equal(lp, lft)
            times = []
            for row in g.itertuples(index=False):
                lines = [next(reader) for _ in range(n)]
                assert all((tuple(x[:4]) == (row.Dataset, row.Instance, row.Scheme, row.Rule) for x in lines))
                b = np.array([x[4:] for x in lines], dtype=int)
                assert np.array_equal(b[:, 0], A.Activity) and np.array_equal(b[:, 4], A.IsDummy)
                st, fn, seq = b[:, 1:4].T
                assert np.array_equal(fn, st + dur) and (st >= est).all() and (st[0] == 0) and (fn.max() == st[-1] == row.Makespan)
                assert (st[e2] >= fn[e1]).all()
                assert np.array_equal(np.sort(seq), np.arange(n)) and (seq[e2] > seq[e1]).all()
                assert hashlib.sha256(','.join(map(str, st)).encode()).hexdigest() == row.ScheduleID
                times.append(st)
                nrows += n
                nsched += 1
            st = np.array(times)
            fn = st + dur
            h = int(fn.max()) + 1
            diff = np.zeros((78, h, 4), dtype=np.int32)
            idx = np.arange(78)[:, None]
            np.add.at(diff, (idx, st), q)
            np.add.at(diff, (idx, fn), -q)
            use = diff.cumsum(axis=1)
            assert (use >= 0).all() and (use <= cap[0]).all()
            assert (use[:, -1] == 0).all()
            for scheme, gg in g.groupby('Scheme'):
                sig = gg.set_index('Rule').ScheduleID
                assert sig.LST == sig.LPF and sig.TRD == sig.DRC
                assert scheme != 'SSGS' or sig.TRS == sig.DRS
                unique.append([*key, scheme, sig.nunique()])
            if len(unique) % 480 == 0:
                print('verified instances', len(unique) // 2, flush=True)
        assert next(reader, None) is None
    assert nrows == 6963840 and nsched == 112320
    v['ARD_rank'] = v.groupby(['Dataset', 'Scheme']).ARD_percent.rank(method='min')
    v.to_csv(root / 'verified_ARD.csv', index=False)
    pd.DataFrame(unique, columns=['Dataset', 'Instance', 'Scheme', 'UniqueSchedules']).to_csv(root / 'unique_schedules.csv', index=False)
    print('ALL PASSED', nsched, nrows, 'negative RD', int((s.RD_percent < 0).sum()), 'unique schedules', sum((x[-1] for x in unique)), flush=True)
    report = {'status': 'passed', 'verified_schedules': nsched, 'activity_rows': nrows, 'instances': len(ag), 'negative_RD': int((s.RD_percent < 0).sum()), 'unique_within_instance_scheme': sum((x[-1] for x in unique)), 'checks': ['source code/reference/archive SHA256', 'record counts and keys', 'reference and lower bounds', 'RD and ARD', 'CPM recurrences', 'activity IDs and dummy flags', 'duration/start/finish/precedence', 'resource event profile', 'sequence and schedule signature', 'known equivalent rule signatures']}
    (root / 'verification.json').write_text(json.dumps(report, indent=2))
    published = pd.read_csv(data_dir / 'published_makespans.csv')
    totals = s.groupby(['Dataset', 'Scheme', 'Rule'], as_index=False).Makespan.sum().rename(columns={'Makespan': 'SumMakespan_current'})
    comparison = published.merge(totals, on=['Dataset', 'Scheme', 'Rule'], validate='one_to_one')
    assert len(comparison) == 18
    comparison['Difference_percent'] = 100 * (comparison.SumMakespan_current - comparison.SumMakespan_Luo2026) / comparison.SumMakespan_Luo2026
    comparison[['Dataset', 'Scheme', 'Rule', 'SumMakespan_current', 'SumMakespan_Luo2026', 'Difference_percent']].to_csv(root / 'external_benchmark.csv', index=False)
    assert np.allclose(comparison.Difference_percent, 0, atol=1e-10, rtol=0)
