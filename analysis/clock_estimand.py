"""Two clocks, three estimands, all inside PhAIL.

- item clock:      y = 1[item completed by tau]     (denominator = scored items)
- operation clock: y = 1[inter-operation interval T <= tau]  (denominator = intervals,
  censored tail and hard-failure ghosts included -- the object PhAIL's KM curve is built on)

Outputs
  results/clock_icc.csv             per cell: p and rho under both clocks, tau = 30/60/120
  results/pooled_rho.csv            pooled ICC with cells (not episodes) as clusters
  results/discernibility_clock.csv  detection rate, item clock vs operation clock
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats as sps
import phail_stats as ps

ROOT = ps.ROOT; OUT = f'{ROOT}/results'
d = ps.load(); OBJECTS = sorted(d.object.unique()); MODELS = ['openpi', 'groot', 'act', 'smolvla']
TAUS = (30, 60, 120)

# ---------- per-cell, both clocks ----------
rows, ITEM, OP = [], {}, {}
for (m, o), g in d.groupby(['model', 'object']):
    for tau in TAUS:
        item_vecs = []
        for _, r in g.iterrows():
            ts = np.array(sorted(r.times)[:int(r.S)], float)
            n_succ = int((ts <= tau).sum())
            item_vecs.append(np.concatenate([np.ones(n_succ), np.zeros(int(r.N) - n_succ)]))
        op_vecs = ps.cell_ops(g, tau)
        ri = ps.icc(item_vecs)[0]
        ro = ps.icc(op_vecs)[0]
        ITEM[(m, o, tau)] = item_vecs
        OP[(m, o, tau)] = op_vecs
        rows.append(dict(model=m, object=o, tau=tau,
                         items=int(sum(len(v) for v in item_vecs)),
                         p_item=float(np.mean(np.concatenate(item_vecs))),
                         rho_item=ri,
                         ops=int(sum(len(v) for v in op_vecs)),
                         p_op=float(np.mean(np.concatenate(op_vecs))),
                         rho_op=ro))
pd.DataFrame(rows).to_csv(f'{OUT}/clock_icc.csv', index=False)

# ---------- pooled, cells as clusters ----------
prow = []
for tau in TAUS:
    groups = [np.concatenate(ITEM[(m, o, tau)]) for m in MODELS for o in OBJECTS]
    groups = [g for g in groups if len(g) > 0]
    rho, m_, N, n0 = ps.icc(groups)
    prow.append(dict(kind='cells-as-clusters (item clock)', tau=tau, rho=rho,
                     clusters=m_, units=int(N), mean_cluster=n0))
pd.DataFrame(prow).to_csv(f'{OUT}/pooled_rho.csv', index=False)
print(pd.DataFrame(rows).groupby('tau')[['rho_item', 'rho_op', 'p_item', 'p_op']].mean().round(3))
print(pd.read_csv(f'{OUT}/pooled_rho.csv').round(3).to_string(index=False))

# ---------- detection, both clocks (one sampler for both) ----------
PAIRS = [(MODELS[i], MODELS[j]) for i in range(4) for j in range(i + 1, 4)]
N_GRID = (10, 20, 30, 40, 60); OUTER = 200
rng = np.random.default_rng(20261206)

# item clock: [items, succ@30, succ@60, succ@120] per episode
CELL_I, CELL_O = {}, {}
for (m, o), g in d.groupby(['model', 'object']):
    ri, ro = [], []
    for _, r in g.iterrows():
        ts = np.array(sorted(r.times)[:int(r.S)], float)
        ri.append([int(r.N)] + [int((ts <= t).sum()) for t in TAUS])
        n_inf = int(r.n_fail_cand) + (1 if r.outcome == 'Safety' else 0)
        tp = ps.t_pairs(r.times, r.duration_s, int(r.N), n_inf)
        ro.append([len(tp)] + [int(sum(1 for t, e in tp if t <= tau)) for tau in TAUS])
    CELL_I[(m, o)] = np.array(ri, float)
    CELL_O[(m, o)] = np.array(ro, float)

RHO_I = {(r.model, r.object, r.tau): r.rho for r in pd.read_csv(f'{OUT}/phail_icc.csv').itertuples()}
RHO_O = {(m, o, t): ps.icc(OP[(m, o, t)])[0] for m in MODELS for o in OBJECTS for t in TAUS}


def hit(clock, tau, a, b, N):
    src, rho = (CELL_I, RHO_I) if clock == 'item' else (CELL_O, RHO_O)
    j = TAUS.index(tau) + 1
    sa = sb = na = nb = 0
    for o in OBJECTS:
        A = src[(a, o)]; B = src[(b, o)]
        ia = rng.integers(0, len(A), N); ib = rng.integers(0, len(B), N)
        sa += A[ia, j].sum(); na += A[ia, 0].sum()
        sb += B[ib, j].sum(); nb += B[ib, 0].sum()
    pa, pb = sa / na, sb / nb
    ra = np.mean([rho[(a, o, tau)] for o in OBJECTS])
    rb = np.mean([rho[(b, o, tau)] for o in OBJECTS])
    Ja, Jb = na / (N * 4), nb / (N * 4)
    va = max(pa * (1 - pa), 1e-9) * (1 + (Ja - 1) * ra) / na
    vb = max(pb * (1 - pb), 1e-9) * (1 + (Jb - 1) * rb) / nb
    return 2 * (1 - sps.norm.cdf(abs((pa - pb) / np.sqrt(va + vb)))) < 0.05


res = []
for a, b in PAIRS:
    for N in N_GRID:
        acc = {f'{c}{t}': 0 for c in ('item', 'op') for t in TAUS}
        for _ in range(OUTER):
            for tau in TAUS:
                for clock in ('item', 'op'):
                    acc[f'{clock}{tau}'] += hit(clock, tau, a, b, N)
        res.append(dict(pair=f'{a} vs {b}', N=N, **{k: v / OUTER for k, v in acc.items()}))
r = pd.DataFrame(res); r.to_csv(f'{OUT}/discernibility_clock.csv', index=False)
print('\nmeans by N:\n', r.groupby('N')[['item30', 'op30', 'item60', 'op60', 'item120', 'op120']].mean().round(3))
