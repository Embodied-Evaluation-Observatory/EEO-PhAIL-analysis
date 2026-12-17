"""Parallel version: Type-I and detection at B = 999 with p = (1+#)/(B+1).

The resolution question: B = 50 puts p on a grid of 1/51, so a size-correct test
at alpha = 0.05 rejects at most 2/51 of the time under the null (conservative by
1.1 pp) and cannot resolve small distances. B = 999 removes the grid.

Writes results/ks_type1_b999.csv and results/discernibility_b999.csv.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats as sps
from multiprocessing import Pool
import phail_stats as ps

ROOT = ps.ROOT; OUT = f'{ROOT}/results'
d = ps.load()
OBJECTS = sorted(d.object.unique())
MODELS = ['openpi', 'groot', 'act', 'smolvla']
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
        pairs.append((np.array([x[0] for x in p], float), np.array([x[1] for x in p], float)))
    CELL[(m, o)] = np.array(rows, float)
    TP[(m, o)] = pairs

def curves(eps):
    if not eps:
        return np.zeros_like(GRID)
    t = np.concatenate([x[0] for x in eps]); e = np.concatenate([x[1] for x in eps])
    return ps.km_curve(list(zip(t, e)), GRID)

B = 999
SEED = 20261208

def type1(job):
    m, splits, seed = job
    rng = np.random.default_rng(seed)
    rej, pv = 0, []
    for _ in range(splits):
        idxs = {}
        for o in OBJECTS:
            idx = rng.permutation(len(TP[(m, o)])); h = len(idx) // 2
            idxs[o] = (idx[:h], idx[h:2 * h])
        Dobs = float(np.mean([max(np.abs(curves([TP[(m, o)][i] for i in idxs[o][0]]) -
                                  curves([TP[(m, o)][i] for i in idxs[o][1]]))) for o in OBJECTS]))
        ge = 0
        for _ in range(B):
            dp = []
            for o in OBJECTS:
                pool = TP[(m, o)]; m2 = len(pool); h = len(pool) // 2
                j1 = rng.integers(0, m2, h); j2 = rng.integers(0, m2, h)
                dp.append(max(np.abs(curves([pool[i] for i in j1]) - curves([pool[i] for i in j2]))))
            ge += float(np.mean(dp)) >= Dobs
        p = (1 + ge) / (B + 1); pv.append(p); rej += p < 0.05
    r = rej / splits
    return dict(kind='macro-KS', B=B, model=m, tau=120, n_tests=splits, rejection_rate=r,
                mean_p=float(np.mean(pv)), se=float(np.sqrt(r * (1 - r) / splits)))

def detect(job):
    a, b, N, outer, seed = job
    rng = np.random.default_rng(seed)
    hit = {f'binary{t}': 0 for t in TAUS}; hit['ks'] = 0
    for _ in range(outer):
        sa = {t: 0 for t in TAUS}; sb = {t: 0 for t in TAUS}; na = nb = 0
        armA, armB = [], []
        for o in OBJECTS:
            ea, eb = CELL[(a, o)], CELL[(b, o)]
            ia = rng.integers(0, len(ea), N); ib = rng.integers(0, len(eb), N)
            A, Bm = ea[ia], eb[ib]
            na += A[:, 0].sum(); nb += Bm[:, 0].sum()
            for j, t in enumerate(TAUS):
                sa[t] += A[:, j + 1].sum(); sb[t] += Bm[:, j + 1].sum()
            armA.append(ia); armB.append(ib)
        for j, t in enumerate(TAUS):
            pa_, pb_ = sa[t] / na, sb[t] / nb
            ra = float(np.mean([RHO[(a, o, t)] for o in OBJECTS]))
            rb = float(np.mean([RHO[(b, o, t)] for o in OBJECTS]))
            Ja, Jb = na / (N * 4), nb / (N * 4)
            va = max(pa_ * (1 - pa_), 1e-9) * (1 + (Ja - 1) * ra) / na
            vb = max(pb_ * (1 - pb_), 1e-9) * (1 + (Jb - 1) * rb) / nb
            z = (pa_ - pb_) / np.sqrt(va + vb)
            hit[f'binary{t}'] += 2 * (1 - sps.norm.cdf(abs(z))) < 0.05
        Dobs = float(np.mean([max(np.abs(curves([TP[(a, o)][i] for i in armA[k]]) -
                                   curves([TP[(b, o)][i] for i in armB[k]])))
                              for k, o in enumerate(OBJECTS)]))
        ge = 0
        for _ in range(B):
            dp = []
            for k, o in enumerate(OBJECTS):
                pool = TP[(a, o)] + TP[(b, o)]; m2 = len(pool)
                j1 = rng.integers(0, m2, N); j2 = rng.integers(0, m2, N)
                dp.append(max(np.abs(curves([pool[i] for i in j1]) - curves([pool[i] for i in j2]))))
            ge += float(np.mean(dp)) >= Dobs
        hit['ks'] += ((1 + ge) / (B + 1)) < 0.05
    return dict(pair=f'{a} vs {b}', N=N, B=B, OUTER=outer, **{k: v / outer for k, v in hit.items()})

if __name__ == '__main__':
    t0 = time.time()
    SPLITS, OUTER = 200, 100
    N_GRID = (10, 20, 30, 40, 60)
    with Pool(8) as pool:
        t1 = pool.map(type1, [(m, SPLITS, SEED + i) for i, m in enumerate(MODELS)])
        print('type-I', pd.DataFrame(t1).round(3).to_string(index=False), flush=True)
        pd.DataFrame(t1).to_csv(f'{OUT}/ks_type1_b999.csv', index=False)
        jobs = [(a, b, N, OUTER, SEED + 100 + k) for k, (a, b, N) in
                enumerate((a, b, N) for a, b in PAIRS for N in N_GRID)]
        res = pool.map(detect, jobs)
    df = pd.DataFrame(res)
    df.to_csv(f'{OUT}/discernibility_b999.csv', index=False)
    print('means by N:\n', df.groupby('N')[['binary30', 'binary60', 'binary120', 'ks']].mean().round(3).to_string())
    print('done in %.1f min' % ((time.time() - t0) / 60), flush=True)
