"""Type-I error of the macro-KS test (KM curves + pooled permutation p) under a
same-model split: both arms come from the same policy."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats as sps
import phail_stats as ps

ROOT = ps.ROOT; OUT = f'{ROOT}/results'
d = ps.load(); OBJECTS = sorted(d.object.unique()); MODELS = ['openpi','groot','act','smolvla']
GRID = np.arange(0, 241, 2.0)
TP = {}
for (m, o), g in d.groupby(['model','object']):
    pairs = []
    for _, r in g.iterrows():
        n_inf = int(r.n_fail_cand) + (1 if r.outcome == 'Safety' else 0)
        p = ps.t_pairs(r.times, r.duration_s, r.N, n_inf)
        pairs.append((np.array([x[0] for x in p], float), np.array([x[1] for x in p], float)))
    TP[(m,o)] = pairs

def curve(eps):
    t = np.concatenate([x[0] for x in eps]); e = np.concatenate([x[1] for x in eps])
    return ps.km_curve(list(zip(t,e)), GRID)

rng = np.random.default_rng(20261207)
SPLITS, PERM = 100, 50
rows = []
for m in MODELS:
    rej, pv = 0, []
    for _ in range(SPLITS):
        idxs = {}
        for o in OBJECTS:
            idx = rng.permutation(len(TP[(m,o)])); h = len(idx)//2
            idxs[o] = (idx[:h], idx[h:2*h])
        D = [max(np.abs(curve([TP[(m,o)][i] for i in idxs[o][0]]) -
                      curve([TP[(m,o)][i] for i in idxs[o][1]]))) for o in OBJECTS]
        Dobs = float(np.mean(D)); ge = 0
        for _ in range(PERM):
            dp = []
            for o in OBJECTS:
                pool = TP[(m,o)]; m2 = len(pool); h = len(pool)//2
                j1 = rng.integers(0, m2, h); j2 = rng.integers(0, m2, h)
                dp.append(max(np.abs(curve([pool[i] for i in j1]) - curve([pool[i] for i in j2]))))
            ge += float(np.mean(dp)) >= Dobs
        p = (1 + ge) / (PERM + 1); pv.append(p); rej += p < 0.05
    rows.append(dict(kind='macro-KS', model=m, tau=120, n_tests=SPLITS,
                     rejection_rate=round(rej/SPLITS, 3), mean_p=round(float(np.mean(pv)), 3)))
new = pd.DataFrame(rows)
cal = pd.read_csv(f'{OUT}/null_calibration.csv'); cal = cal[cal.kind != 'macro-KS']
pd.concat([cal, new], ignore_index=True).to_csv(f'{OUT}/null_calibration.csv', index=False)
print(new.to_string(index=False))
