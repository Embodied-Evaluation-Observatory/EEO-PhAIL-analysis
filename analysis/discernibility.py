"""Detection rate of binary F(tau) vs macro-KS at a fixed episode budget N.

Binary: two-proportion z with the design-effect corrected variance (cluster = episode,
rho measured per (model, object, tau)).
KS: macro-average of per-object KS distances between Kaplan-Meier F(t) curves on
inter-operation times (right-censored tail + ghost events), p-value from a
pooled-resample episode permutation (the calibration PhAIL itself uses).
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats as sps
import phail_stats as ps

ROOT = ps.ROOT; OUT = f'{ROOT}/results'
d = ps.load()
OBJECTS = sorted(d.object.unique()); MODELS = ['openpi','groot','act','smolvla']
PAIRS = [(MODELS[i], MODELS[j]) for i in range(4) for j in range(i + 1, 4)]
TAUS = (30, 60, 120)
GRID = np.arange(0, 241, 2.0)
RHO = {(r.model, r.object, r.tau): r.rho for r in pd.read_csv(f'{OUT}/phail_icc.csv').itertuples()}

CELL, TP = {}, {}
for (m, o), g in d.groupby(['model', 'object']):
    rows, pairs = [], []
    for _, r in g.iterrows():
        ts = np.array(sorted(r.times)[:r.S], float)
        rows.append([r.N] + [int((ts <= tau).sum()) for tau in TAUS])
        n_inf = int(r.n_fail_cand) + (1 if r.outcome == 'Safety' else 0)
        p = ps.t_pairs(r.times, r.duration_s, r.N, n_inf)
        t = np.array([x[0] for x in p], float); e = np.array([x[1] for x in p], float)
        pairs.append((t, e))
    CELL[(m, o)] = np.array(rows, float); TP[(m, o)] = pairs

def curves(eps):
    t = np.concatenate([x[0] for x in eps]) if eps else np.zeros(1)
    e = np.concatenate([x[1] for x in eps]) if eps else np.zeros(1)
    return ps.km_curve(list(zip(t, e)), GRID)

def macro(armA, armB):
    return np.mean([max(np.abs(curves(a) - curves(b))) for a, b in zip(armA, armB)])

N_GRID = (10, 20, 30, 40, 60); OUTER = 200; PERM = 50
rng = np.random.default_rng(20261205)
res = []
for a, b in PAIRS:
    for N in N_GRID:
        hit = {f'binary{t}': 0 for t in TAUS}; hit['ks'] = 0
        for _ in range(OUTER):
            sa = {t: 0 for t in TAUS}; sb = {t: 0 for t in TAUS}; na = nb = 0
            armA, armB = [], []
            for o in OBJECTS:
                ea, eb = CELL[(a, o)], CELL[(b, o)]
                ia = rng.integers(0, len(ea), N); ib = rng.integers(0, len(eb), N)
                A, B = ea[ia], eb[ib]
                na += A[:, 0].sum(); nb += B[:, 0].sum()
                for j, t in enumerate(TAUS):
                    sa[t] += A[:, j + 1].sum(); sb[t] += B[:, j + 1].sum()
                armA.append(ia); armB.append(ib)
            for j, t in enumerate(TAUS):
                pa, pb = sa[t] / na, sb[t] / nb
                ra = float(np.mean([RHO[(a, o, t)] for o in OBJECTS]))
                rb = float(np.mean([RHO[(b, o, t)] for o in OBJECTS]))
                Ja, Jb = na / (N * 4), nb / (N * 4)
                va = max(pa * (1 - pa), 1e-9) * (1 + (Ja - 1) * ra) / na
                vb = max(pb * (1 - pb), 1e-9) * (1 + (Jb - 1) * rb) / nb
                z = (pa - pb) / np.sqrt(va + vb)
                hit[f'binary{t}'] += 2 * (1 - sps.norm.cdf(abs(z))) < 0.05
            Dobs = float(np.mean([max(np.abs(curves([TP[(a, o)][i] for i in armA[k]]) -
                                       curves([TP[(b, o)][i] for i in armB[k]])))
                                  for k, o in enumerate(OBJECTS)]))
            ge = 0
            for _ in range(PERM):
                dperm = []
                for k, o in enumerate(OBJECTS):
                    pool = TP[(a, o)] + TP[(b, o)]; m2 = len(pool)
                    j1 = rng.integers(0, m2, N); j2 = rng.integers(0, m2, N)
                    dperm.append(max(np.abs(curves([pool[i] for i in j1]) - curves([pool[i] for i in j2]))))
                ge += float(np.mean(dperm)) >= Dobs
            hit['ks'] += ((1 + ge) / (PERM + 1)) < 0.05
        res.append(dict(pair=f'{a} vs {b}', N=N, **{k: v / OUTER for k, v in hit.items()}))
r = pd.DataFrame(res); r.to_csv(f'{OUT}/discernibility.csv', index=False)
for k in ('binary30','binary60','binary120','ks'):
    print(f'--- {k} ---'); print(r.pivot(index='N', columns='pair', values=k).round(2).to_string())
print('\nmeans:\n', r.groupby('N')[['binary30','binary60','binary120','ks']].mean().round(3))
