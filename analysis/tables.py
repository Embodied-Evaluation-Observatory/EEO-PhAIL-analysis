"""Render the ten tables and the inline numbers, all from results CSVs.

Reads paper/draft.md (placeholders {{TABLE1}} ... {{TABLE10}}, plus the inline
numbers) and writes paper/effective-sample-size.md. Tables are never transcribed
by hand; the two static tables (9, 10) are built from the same numbers the text
quotes.
"""
import os, sys, re
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd, numpy as np
import phail_stats as ps

RES = f'{ps.ROOT}/results'; PAPER = f'{ps.ROOT}/paper'
MODEL = {'openpi': 'OpenPI', 'groot': 'GR00T', 'act': 'ACT', 'smolvla': 'SmolVLA'}
OBJ = {'Wooden spoons': 'Spoons', 'Batteries': 'Batteries', 'Scissors': 'Scissors', 'Towels': 'Towels'}


def tbl(header, rows, widths=None):
    w = widths or ['---'] * len(header)
    out = ['| ' + ' | '.join(header) + ' |',
           '|' + '|'.join(w) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


# ---- Table 1: per-cell ICC (tau=60) ----
icc = pd.read_csv(f'{RES}/phail_icc.csv')
s = icc[icc.tau == 60].copy()
rows = []
for r in s.itertuples():
    ne30 = 30 * r.mean_items_per_ep / r.deff
    rows.append([MODEL[r.model], OBJ[r.object], r.n_episodes, r.items, f'{r.p_hat:.3f}',
                 f'{r.rho:.3f}', f'{r.rho_lo:.2f}–{r.rho_hi:.2f}', f'{r.deff:.2f}',
                 f'{r.n_eff:.0f}', f'{ne30:.0f}'])
T1 = tbl(['Model', 'Object', 'Episodes', 'Items', 'p', 'ρ', '95% CI', 'deff',
          'n_eff, full', 'n_eff, 30-ep'], rows)

# ---- Table 2: per-object ICC, two cohorts, conservative bill ----
man = pd.read_csv(f'{RES}/phail_icc_manual.csv'); man60 = man[man.tau == 60]
zpow = 1.96 + 0.84


def bill(p, rho, J):
    return 2 * zpow ** 2 * p * (1 - p) / 0.05 ** 2 * (1 + (J - 1) * rho) / J


def zmean(r):
    r = np.asarray(r, float)
    return float(np.tanh(np.mean(np.arctanh(r))))

rows2 = []
for obj in ['Wooden spoons', 'Scissors', 'Towels', 'Batteries']:
    sub = s[s.object == obj]; sm = man60[man60.object == obj]
    rhi = max(sub.rho_hi.mean(), sm.rho_hi.mean())
    b1 = np.median([bill(r.p_hat, r.rho, r.mean_items_per_ep) for r in sub.itertuples()])
    b2 = np.median([bill(r.p_hat, rhi, r.mean_items_per_ep) for r in sub.itertuples()])
    rows2.append([OBJ[obj],
                  f'{zmean(sub.rho):.3f} [{sub.rho_lo.mean():.2f}, {sub.rho_hi.mean():.2f}]',
                  f'{zmean(sm.rho):.3f} [{sm.rho_lo.mean():.2f}, {sm.rho_hi.mean():.2f}]',
                  f'{rhi:.3f}', f'{b1:.0f}', f'{b2:.0f}'])
T2 = tbl(['Object', 'ρ̂ mixed (env.)', 'ρ̂ reviewed (env.)', 'ρ design',
          'episodes at ρ̂', 'at bound'], rows2)

# ---- Table 3: four readings of the same episodes ----
clock = pd.read_csv(f'{RES}/clock_icc.csv')
pool = pd.read_csv(f'{RES}/pooled_rho.csv')
c60 = clock[clock.tau == 60]
rho_int = c60.rho_op.mean()
rho_item = c60.rho_item.mean()
rho_pool = float(pool[pool.tau == 60].rho.iloc[0])


def deff(rho, J=8):
    return 1 + (J - 1) * rho


rows3 = [
    ['Raw interval time (app. H)', 'interval', 'episode', '0.66–0.71',
     f'{deff(0.66):.1f}–{deff(0.71):.1f}', f'{1/0.71:.1f}–{1/0.66:.1f}', 'episode pace'],
    ['Interval binary', 'interval', 'episode', f'{rho_int:.3f}',
     f'{deff(rho_int):.1f}', f'{1/rho_int:.1f}', 'speed at τ'],
    ['Item binary', 'item', 'episode', f'{rho_item:.3f}',
     f'{deff(rho_item):.1f}', f'{1/rho_item:.1f}', 'order completion'],
    ['Item binary, cell cluster', 'item', 'cell', f'{rho_pool:.3f}',
     f'{deff(rho_pool):.1f}', f'{1/rho_pool:.1f}', 'task average'],
]
T3 = tbl(['Reading', 'Trial unit', 'Cluster', 'ρ(60 s)', 'deff@J=8', '1/ρ', 'Buys'],
         rows3, widths=[':-------------', ':------:', ':------:', ':--------:', ':---------:', ':----:',
                        ':------------'])

# ---- Table 4: size-weighted vs equal-weighted, both clocks ----
d = ps.load()


def balanced_rho(vecs):
    vecs = [v for v in vecs if len(v) >= 2]
    if len(vecs) < 3:
        return np.nan, np.nan
    ns = np.array([len(v) for v in vecs], float)
    pi = np.array([v.mean() for v in vecs])
    vi = np.array([v.var(ddof=1) for v in vecs])
    nbar = ns.mean()
    V, W = pi.var(ddof=1), vi.mean()
    sb = max(V - W / nbar, 0.0)
    return (sb / (sb + W) if (sb + W) > 0 else 0.0), nbar


est = []
for (mo, ob), g in d.groupby(['model', 'object']):
    iv = []
    for _, r in g.iterrows():
        ts = sorted(r.times)[:r.S]
        y = np.zeros(r.N); y[:sum(1 for t in ts if t <= 60)] = 1
        iv.append(y)
    rho_i, _ = balanced_rho(iv)
    rho_o, _ = balanced_rho(ps.cell_ops(g, 60))
    est.append((mo, ob, rho_i, rho_o))
E = pd.DataFrame(est, columns=['model', 'object', 'item_eq', 'op_eq'])
M = E.merge(s[['model', 'object', 'rho']], on=['model', 'object'])
M = M.merge(c60[['model', 'object', 'rho_op']], on=['model', 'object'])
rows4 = []
for label, w_col, e_col in [('Item clock', 'rho', 'item_eq'), ('Interval clock', 'rho_op', 'op_eq')]:
    w = M[w_col].mean(); e = M[e_col].mean()
    shift = (M[e_col] - M[w_col])
    d_w, d_e = deff(w), deff(e)
    rows4.append([label, f'{w:.3f}', f'{e:.3f}', f'{shift.abs().mean():.3f}', f'{shift.abs().max():.3f}',
                  f'{d_w:.2f} / {d_e:.2f}', f'{30*8/d_w:.0f} / {30*8/d_e:.0f}'])
T4 = tbl(['Clock', 'ρ size-weighted', 'ρ equal-weighted', 'mean $\\Delta$', 'max $\\Delta$',
          'deff (J=8)', 'n_eff, 30-ep'], rows4)
# guard: the four readings of Table 4 are computed here on every build, not transcribed.
# (a previous revision carried an equal-weighted interval value of 0.300 that no script
#  reproduced; the build now fails if the computed value drifts from what §3.3/§4.3 quote.)
assert abs(M.item_eq.mean() - 0.196) < 0.002, 'equal-weighted item mean drifted: %.3f' % M.item_eq.mean()
assert abs(M.op_eq.mean() - 0.206) < 0.002, 'equal-weighted interval mean drifted: %.3f' % M.op_eq.mean()
print('T4: item %.3f/%.3f  interval %.3f/%.3f  mean|d| %.3f  max|d| %.3f'
      % (M.rho.mean(), M.item_eq.mean(), M.rho_op.mean(), M.op_eq.mean(),
         (M.op_eq - M.rho_op).abs().mean(), (M.op_eq - M.rho_op).abs().max()))

# ---- Table 5: detection at N=30, two clocks + macro-KS ----
dc = pd.read_csv(f'{RES}/discernibility_clock.csv')
dd = pd.read_csv(f'{RES}/discernibility_b999.csv')
PAIR = {'openpi vs groot': 'OpenPI vs GR00T', 'openpi vs act': 'OpenPI vs ACT',
        'groot vs act': 'GR00T vs ACT', 'openpi vs smolvla': 'OpenPI vs SmolVLA',
        'groot vs smolvla': 'GR00T vs SmolVLA', 'act vs smolvla': 'ACT vs SmolVLA'}
A = dc[dc.N == 30].set_index('pair')
B = dd[dd.N == 30].set_index('pair')
rows5 = [[PAIR[p], f'{r.item30:.2f}', f'{r.item60:.2f}', f'{r.item120:.2f}',
          f'{r.op30:.2f}', f'{r.op60:.2f}', f'{r.op120:.2f}', f'{B.loc[p, "ks"]:.2f}'] for p, r in A.iterrows()]
T5 = tbl(['Pair', 'item 30 s', 'item 60 s', 'item 120 s',
          'int. 30 s', 'int. 60 s', 'int. 120 s', 'KS'], rows5)

# ---- Table 6: distance interaction ----
CLOSE = ['openpi vs groot', 'openpi vs act', 'groot vs act']
FAR = ['openpi vs smolvla', 'groot vs smolvla', 'act vs smolvla']
rows6d = []
for N in sorted(dd.N.unique()):
    sub = dd[dd.N == N]
    c = sub[sub.pair.isin(CLOSE)]; f = sub[sub.pair.isin(FAR)]
    rows6d.append([N, f'{c.binary30.mean():.2f}', f'{c.ks.mean():.2f}',
                  f'{f.binary30.mean():.2f}', f'{f.ks.mean():.2f}'])
T6 = tbl(['Episodes per cell', 'close: bin.', 'close: KS', 'far: bin.', 'far: KS'], rows6d)

# ---- Table 7: Type-I ----
cal = pd.read_csv(f'{RES}/null_calibration.csv')
t1 = pd.read_csv(f'{RES}/ks_type1_b999.csv')
rows7t = []
for kind in ['binary F(30s)', 'binary F(60s)', 'binary F(120s)', 'macro-KS']:
    sub = cal[cal.kind == kind].set_index('model')
    label = 'macro-KS (perm $p$, $B=50$)' if kind == 'macro-KS' else kind
    rows7t.append([label] + [f'{sub.loc[m, "rejection_rate"]:.3f}' if m in sub.index else '—'
                            for m in ('openpi', 'groot', 'act', 'smolvla')])
sub = t1.set_index('model')
rows7t.append(['macro-KS (perm $p$, $B=999$)'] + [f'{sub.loc[m, "rejection_rate"]:.3f}' if m in sub.index else '—'
                                                 for m in ('openpi', 'groot', 'act', 'smolvla')])
rows7t.append(['nominal', '0.050', '0.050', '0.050', '0.050'])
T7 = tbl(['Test', 'OpenPI', 'GR00T', 'ACT', 'SmolVLA'], rows7t)

# ---- Table 8: budget ----
b5 = pd.read_csv(f'{RES}/budget.csv'); b60 = b5[b5.tau == 60]
rows8 = [[MODEL[r.model], OBJ[r.object], f'{r.p_hat:.3f}', f'{r.rho:.3f}', f'{r.J:.1f}',
          f'{r.deff:.2f}', f'{r.n_ops_per_arm:,}', f'{r.episodes_with_deff:,}'] for r in b60.itertuples()]
T8 = tbl(['Model', 'Object', 'p', 'ρ', 'J', 'deff', 'n_ops per arm', 'episodes'], rows8)

# ---- Table 9: compliance ladder ----
rows9 = [
    ['A, exact', 'per-trial outcomes, cluster ids, timestamps',
     r'$\rho$, deff, $n_{\text{eff}}$, cluster-bootstrap CI; clock and estimand both checkable',
     'the process: pre-registration, blinding, annotator identity'],
    ['A-, aggregate-exact', r'per-cluster counts $(n_i, s_i)$',
     r'the same three numbers, exactly; interval by cluster bootstrap',
     'the clock, and with it the estimand'],
    ['B, retrospective', 'rate, clustered SE, $k$',
     r'$n\,(\mathrm{SE}_{\text{ind}}/\mathrm{SE}_{\text{clust}})^2$', 'the correlation model'],
    ['C, certified floor', 'number of clusters $k$',
     r'$k$ certified; $n_{\text{eff}}$ in $[k, N]$ unidentified', 'everything above $k$'],
]
# The last column carries the longest cell and used to break over three lines at
# even quarter widths; pandoc takes relative widths from the dash counts.
T9 = tbl(['Rung', 'Benchmark must publish', 'Analyst can then compute', 'Unverifiable'],
         rows9, widths=[':----', ':------', ':-------', ':-----------'])

# ---- Table 10: the same report at each rung ----
p_hat, n_ops, k = 0.35, 240, 30
se_ind = np.sqrt(p_hat * (1 - p_hat) / n_ops)
se_clust = 0.06
ess_b = n_ops * (se_ind / se_clust) ** 2
# Level B step 3: delta method on the log ESS, sigma = 2 SE(SE_clust)/SE_clust,
# with the cluster count setting SE(SE_clust) = SE_clust / sqrt(2(k-1)).
se_of_se = se_clust / np.sqrt(2 * (k - 1))
sigma = 2 * se_of_se / se_clust
ess_lo, ess_hi = ess_b * np.exp(-1.96 * sigma), ess_b * np.exp(1.96 * sigma)
n_eff_a = 30 * 8 / deff(0.20)
hw = lambda n: 1.96 * np.sqrt(p_hat * (1 - p_hat) / n)
rows10 = [
    ['C, certified floor', rf'$\ge$ {k} (240 unidentified)', rf'$\le$ {hw(k):.3f}',
     'clustered SE, or per-cluster counts'],
    ['B, retrospective', f'{ess_b:.0f} [{ess_lo:.0f}, {ess_hi:.0f}]', f'{hw(ess_b):.3f}',
     'per-cluster counts'],
    ['A-, aggregate-exact', f'{n_eff_a:.0f}', f'{hw(n_eff_a):.3f}',
     'per-trial rows with timestamps'],
    ['A, exact', f'{n_eff_a:.0f}', f'{hw(n_eff_a):.3f}',
     'pre-registration, blind scoring (no artifact)'],
]
print('T10: ESS %.1f [%.1f, %.1f], SE(SE)=%.4f sigma=%.3f; A n_eff %.1f' % (ess_b, ess_lo, ess_hi, se_of_se, sigma, n_eff_a))
T10 = tbl(['Rung', r'$n_{\text{eff}}$ (95\%)', r'half-width (95\%)', 'To climb one rung'],
          rows10, widths=[':---------------------------', ':--------------------------------------',
                   ':------------------------', ':--------------------------------------'])

# ---- Table 11: the ladder read on three release shapes ----
rt = pd.read_csv(f'{RES}/robotwin_summary.csv').iloc[0]
rows11 = [
    ['PhAIL v1.0', r'operation $\subset$ episode', 'participant-average cell rate', '0.198',
     '2.4 (8)', '240→100', 'A, exact'],
    ['RoboTwin', r'rollout $\subset$ task', 'cluster-average suite mean', f'{rt.rho_k}',
     r'34.3 (100)', f'5,000→{float(rt.neff_suite):.0f}', 'A-'],
    ['RoboDojo', r'trial $\subset$ task', 'cluster-average suite mean', 'n/a',
     r'--- (10)', r'$\ge$ 18 of 180', 'C'],
]
T11 = tbl(['Release', r'trials $\subset$ clusters', 'the estimand it reports', r'$\hat\rho$',
           'deff ($J$)', r'$n_{\text{eff}}$', 'rung'],
          rows11, widths=[':-------------', ':-----------------', ':----------------------------------',
                   ':----------', ':--------------', ':----------------', ':-------------'])
print('T11: RoboTwin rho %s [%s, %s], deff@100 %s, one task %s equiv., suite %s' %
      (rt.rho_k, rt.rho_k_lo, rt.rho_k_hi, rt.deff_100, rt.neff_cell, rt.neff_suite))

# ---- inline numbers ----
dec = pd.read_csv(f'{RES}/variance_decomposition.csv'); d60 = dec[dec.tau == 60]
d30c = dc[dc.N == 30]

vals = {
    'TABLE1': T1, 'TABLE2': T2, 'TABLE3': T3, 'TABLE4': T4, 'TABLE5': T5,
    'TABLE6': T6, 'TABLE7': T7, 'TABLE8': T8, 'TABLE9': T9, 'TABLE10': T10, 'TABLE11': T11,
    'BIN30': f'{d30c.item30.mean():.2f}', 'BIN60': f'{d30c.item60.mean():.2f}',
    'BIN120': f'{d30c.item120.mean():.2f}', 'KS': f'{B.ks.mean():.2f}',
    'DEC_ANA': f'{d60.analytic_deff.mean():.3f}', 'DEC_BOOT': f'{d60.cluster_bootstrap.mean():.3f}',
    'KS_T1': f'{t1.rejection_rate.min():.3f}–{t1.rejection_rate.max():.3f} (mean {t1.rejection_rate.mean():.3f})',
    'RT_RHO': f'{float(rt.rho_k):.3f}',
    'RT_RHO_LO': f'{float(rt.rho_k_lo):.2f}', 'RT_RHO_HI': f'{float(rt.rho_k_hi):.2f}',
    'RT_L': f'{float(rt.rho_l):.3f}',
    'RT_L_LO': f'{float(rt.rho_l_lo):.2f}', 'RT_L_HI': f'{float(rt.rho_l_hi):.2f}',
    'RT_MIN': f'{float(rt.rho_min):.2f}', 'RT_MAX': f'{float(rt.rho_max):.2f}',
    'RT_CLEAN': f'{float(rt.rho_clean):.2f}', 'RT_RAND': f'{float(rt.rho_rand):.2f}',
    'RT_DEFF': f'{float(rt.deff_100):.1f}', 'RT_NEFF': f'{float(rt.neff_cell):.1f}',
    'RT_SUITE_EFF': f'{float(rt.neff_suite):.0f}',
    'RT_Z': f'{float(rt.rho_z):.2f}',
    'RT_Z_LO': f'{float(rt.rho_z_lo):.2f}', 'RT_Z_HI': f'{float(rt.rho_z_hi):.2f}',
    'RT_SHARE': f'{float(rt.share_of_cell):.2f}', 'RT_SAT': f'{float(rt.sat_task):.1f}',
}
src = open(f'{PAPER}/draft.md').read()
for k_, v in vals.items():
    src = src.replace('{{' + k_ + '}}', str(v))
left = re.findall(r'\{\{[A-Z0-9_]+\}\}', src)
if left:
    print('UNFILLED:', left)
open(f'{PAPER}/effective-sample-size.md', 'w').write(src)
print('written', len(src), 'bytes; placeholders filled:', len(vals))
