"""Two checks on the detection-rate pipeline.

(1) Type-I error under the null (same-model split): each (model, object) cell is
    split into two pseudo-arms; both come from one policy.
(2) Variance-method decomposition at N = 30: analytic design-effect z vs an
    episode-clustered pooled-resample bootstrap, on the same drawn episodes.
    Isolates 'how the variance is handled' from 'what the F level is'.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats as sps
import phail_stats as ps

ROOT = ps.ROOT; OUT = f'{ROOT}/results'
d = ps.load()
OBJECTS = sorted(d.object.unique()); MODELS = ['openpi', 'groot', 'act', 'smolvla']
TAUS = (30, 60, 120)
RHO = {(r.model, r.object, r.tau): r.rho for r in pd.read_csv(f'{OUT}/phail_icc.csv').itertuples()}

# episode matrix: [N items, #completed<=30, <=60, <=120]
CELL = {}
for (m, o), g in d.groupby(['model', 'object']):
    rows = []
    for _, r in g.iterrows():
        ts = np.array(sorted(r.times)[:r.S], float)
        rows.append([r.N] + [int((ts <= tau).sum()) for tau in TAUS])
    CELL[(m, o)] = np.array(rows, float)

def arm(eps, k):
    return eps[:, k].sum(), eps[:, 0].sum()

def ks_sf(D, n_eff):
    ne = max(n_eff, 1.0)
    lam = (np.sqrt(ne) + 0.12 + 0.11 / np.sqrt(ne)) * D
    return min(1.0, 2 * sum((-1) ** (j - 1) * np.exp(-2 * j * j * lam * lam) for j in range(1, 101)))

rng = np.random.default_rng(20261206)

# ---------- (1) null calibration ----------
rows = []
for m in MODELS:
    for k, tau in zip((1, 2, 3), TAUS):
        rej = excess = 0; pvals = []
        for o in OBJECTS:
            eps = CELL[(m, o)]; n = len(eps)
            for _ in range(100):
                idx = rng.permutation(n); h = n // 2
                A, B = eps[idx[:h]], eps[idx[h:2 * h]]
                sa, na = arm(A, k); sb, nb = arm(B, k)
                pa, pb = sa / na, sb / nb
                rho = RHO[(m, o, tau)]
                Ja, Jb = na / h, nb / h
                va = max(pa * (1 - pa), 1e-9) * (1 + (Ja - 1) * rho) / na
                vb = max(pb * (1 - pb), 1e-9) * (1 + (Jb - 1) * rho) / nb
                p = 2 * (1 - sps.norm.cdf(abs((pa - pb) / np.sqrt(va + vb))))
                pvals.append(p); rej += p < 0.05
        rows.append(dict(kind=f'binary F({tau}s)', model=m, tau=tau, n_tests=len(pvals),
                         rejection_rate=round(rej / len(pvals), 3), mean_p=round(float(np.mean(pvals)), 3)))
# macro-KS null on the same random splits
for m in MODELS:
    pvals = []
    for _ in range(100):
        Ds, nes = [], []
        for o in OBJECTS:
            eps = CELL[(m, o)]; n = len(eps); idx = rng.permutation(n); h = n // 2
            A, B = eps[idx[:h]], eps[idx[h:2 * h]]
            ta = np.concatenate([np.repeat(np.arange(0), 1)]) if False else None
            # rebuild raw times for KS on this split
            raw = d[(d.model == m) & (d.object == o)]
            rr = [(np.array(sorted(r.times)[:r.S], float), r.N) for _, r in raw.iterrows()]
            tA = np.concatenate([rr[i][0] for i in idx[:h]])
            tB = np.concatenate([rr[i][0] for i in idx[h:2 * h]])
            if len(tA) > 2 and len(tB) > 2:
                Ds.append(sps.ks_2samp(tA, tB).statistic)
                ia = sum(rr[i][1] for i in idx[:h]); ib = sum(rr[i][1] for i in idx[h:2 * h])
                nae = ia / (1 + (ia / h - 1) * RHO[(m, o, 120)])
                nbe = ib / (1 + (ib / h - 1) * RHO[(m, o, 120)])
                nes.append(nae * nbe / (nae + nbe))
        if Ds:
            pvals.append(ks_sf(float(np.mean(Ds)), float(np.mean(nes))))
    rows.append(dict(kind='macro-KS', model=m, tau=120, n_tests=len(pvals),
                     rejection_rate=round(sum(p < .05 for p in pvals) / len(pvals), 3),
                     mean_p=round(float(np.mean(pvals)), 3)))
cal = pd.DataFrame(rows); cal.to_csv(f'{OUT}/null_calibration.csv', index=False)
print(cal.to_string(index=False))
print('\nType-I mean by kind at tau=60:', cal[(cal.kind.str.contains('60'))].rejection_rate.mean().round(3))

# ---------- (2) variance-method decomposition ----------
PAIRS = [(MODELS[i], MODELS[j]) for i in range(4) for j in range(i + 1, 4)]
NS, OUTER, BOOT = 30, 200, 200
rows = []
for a, b in PAIRS:
    for k, tau in zip((1, 2, 3), TAUS):
        n_ana = n_boot = n_naive = 0
        for _ in range(OUTER):
            sa = sb = na = nb = 0
            pools = {}
            for o in OBJECTS:
                ea, eb = CELL[(a, o)], CELL[(b, o)]
                ia = rng.integers(0, len(ea), NS); ib = rng.integers(0, len(eb), NS)
                A, B = ea[ia], eb[ib]
                sa += A[:, k].sum(); na += A[:, 0].sum()
                sb += B[:, k].sum(); nb += B[:, 0].sum()
                pools[o] = np.vstack([A, B])
            pa, pb = sa / na, sb / nb
            d_obs = pa - pb
            ra = float(np.mean([RHO[(a, o, tau)] for o in OBJECTS]))
            rb = float(np.mean([RHO[(b, o, tau)] for o in OBJECTS]))
            Ja, Jb = na / (NS * 4), nb / (NS * 4)
            va = max(pa * (1 - pa), 1e-9) * (1 + (Ja - 1) * ra) / na
            vb = max(pb * (1 - pb), 1e-9) * (1 + (Jb - 1) * rb) / nb
            n_ana += 2 * (1 - sps.norm.cdf(abs(d_obs / np.sqrt(va + vb)))) < .05
            vna = pa * (1 - pa) / na + pb * (1 - pb) / nb        # ignore clustering
            n_naive += 2 * (1 - sps.norm.cdf(abs(d_obs / np.sqrt(vna)))) < .05
            # pooled-resample bootstrap under H0
            dstar = np.zeros(BOOT)
            for o in OBJECTS:
                pool = pools[o]; m2 = len(pool)
                i1 = rng.integers(0, m2, (BOOT, NS)); i2 = rng.integers(0, m2, (BOOT, NS))
                s1 = pool[i1, k].sum(1); n1 = pool[i1, 0].sum(1)
                s2 = pool[i2, k].sum(1); n2 = pool[i2, 0].sum(1)
                dstar += (s1 / n1 - s2 / n2)
            dstar /= 4.0
            p = (1 + np.sum(np.abs(dstar) >= abs(d_obs))) / (BOOT + 1)
            n_boot += p < .05
        rows.append(dict(pair=f'{a} vs {b}', tau=tau, naive_binomial=n_naive / OUTER,
                         analytic_deff=n_ana / OUTER, cluster_bootstrap=n_boot / OUTER))
dec = pd.DataFrame(rows); dec.to_csv(f'{OUT}/variance_decomposition.csv', index=False)
print(dec.round(3).to_string(index=False))
print('\nmean by tau:\n', dec.groupby('tau')[['naive_binomial', 'analytic_deff', 'cluster_bootstrap']].mean().round(3))
