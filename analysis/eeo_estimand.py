"""Is the EEO pooled one-way ICC measuring within-cell clustering or between-cell heterogeneity?

(a) simulation: cells drawn from Beta(p0*s, (1-p0)*s), within-cell draws iid Bernoulli.
(b) Tarone-style overdispersion on the real release, once with a common p and once with per-cell p.
(c) session-level (date/rig) overdispersion inside cells that span more than one session.
"""
import collections, json
import numpy as np, pandas as pd
from scipy import stats as sps
import phail_stats as ps

EEO = f'{ps.ROOT}/data/eeo-2026-11-30/attempts.csv'
OUT = f'{ps.ROOT}/results'

att = pd.read_csv(EEO)
att['y'] = att.score.apply(lambda s: None if pd.isna(s) else (1.0 if float(s) >= 0.999 else 0.0))
att = att.dropna(subset=['y'])
att['cell'] = list(zip(att.model, att.task, att.scene.fillna('')))

# ---------------- (a) simulation: zero within-cell correlation -------------- #
def sim_pooled_icc(k=108, m=22, p0=0.39, s=0.39, reps=200, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        p_c = rng.beta(p0 * s, (1 - p0) * s, k)
        G = [rng.binomial(1, p, m) for p in p_c]
        out.append(ps.icc([g.astype(float) for g in G])[0])
    out = np.array(out)
    return dict(k=k, m=m, p0=p0, reps=reps, mean=float(out.mean()),
                lo=float(np.percentile(out, 2.5)), hi=float(np.percentile(out, 97.5)))

sims = []
for p0 in (0.15, 0.25, 0.39):
    for s in (0.25, 0.39, 1.0):
        sims.append(sim_pooled_icc(p0=p0, s=s))
# also the exact configuration of the real data: k=108, m=22
sim = pd.DataFrame(sims)
sim.to_csv(f'{OUT}/eeo_simulation.csv', index=False)
print(sim.to_string(index=False))

# ---------------- (b) overdispersion, common p vs per-cell p ---------------- #
rows = []
for b, g in att.groupby('benchmark'):
    cells = [v.y.values for _, v in g.groupby('cell')]
    cells = [c for c in cells if len(c) >= 2]
    if len(cells) < 2:
        continue
    pbar = float(g.y.mean())
    # common-p version: every deviation attributed to overdispersion (this is what pooled ICC sees)
    X2_common = sum(((c.sum() - len(c) * pbar) ** 2).sum() / (len(c) * pbar * (1 - pbar) + 1e-12)
                    for c in cells)
    # per-cell p: removes between-cell differences; df = sum(n_i - 1)
    X2_within, df = 0.0, 0
    for c in cells:
        p = c.mean()
        if 0 < p < 1:
            X2_within += ((c - p) ** 2).sum() / (p * (1 - p))
            df += len(c) - 1
    rho = float(pd.read_csv(f'{OUT}/eeo_icc.csv').set_index('benchmark').loc[b, 'rho']) \
        if b in pd.read_csv(f'{OUT}/eeo_icc.csv').benchmark.values else np.nan
    rows.append(dict(benchmark=b, n_attempts=len(g), cells=len(cells),
                     rho_pooled=round(rho, 3),
                     X2_common=round(float(X2_common), 1), df_common=len(g) - len(cells),
                     X2_within=round(float(X2_within), 1), df_within=df,
                     disp_ratio_common=round(float(X2_common) / (len(g) - len(cells)), 2),
                     disp_ratio_within=round(float(X2_within) / df, 2) if df else np.nan,
                     p_within_below_05=bool(df and sps.chi2.sf(X2_within, df) > 0.05)))
ov = pd.DataFrame(rows)
ov.to_csv(f'{OUT}/eeo_overdispersion.csv', index=False)
print(ov.to_string(index=False))

# ---------------- (c) session clustering inside cells ---------------------- #
att['session'] = att.date_utc.fillna('') + '|' + att.rig_alias.fillna('')
rows = []
for b, g in att.groupby('benchmark'):
    num, den = 0.0, 0.0
    for _, c in g.groupby('cell'):
        if c.y.nunique() < 2 or c.session.nunique() < 2 or len(c) < 6:
            continue
        # variance of session-level rates around the cell rate, scaled as a one-way ANOVA
        G = [v.y.values for _, v in c.groupby('session') if len(v) >= 2]
        if len(G) < 2:
            continue
        sub = np.concatenate(G)
        k = len(G); N = len(sub)
        gm = sub.mean()
        msw = sum(((v - v.mean()) ** 2).sum() for v in G) / (N - k)
        msb = sum(len(v) * (v.mean() - gm) ** 2 for v in G) / (k - 1)
        n0 = (N - sum(len(v) ** 2 for v in G) / N) / (k - 1)
        if msw > 0:
            r = max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))
            num += r * N; den += N
    rows.append(dict(benchmark=b, rho_session_within_cell=round(num / den, 3) if den else np.nan,
                     weighted_attempts=int(den)))
ss = pd.DataFrame(rows)
ss.to_csv(f'{OUT}/eeo_session_icc.csv', index=False)
print(ss.to_string(index=False))
