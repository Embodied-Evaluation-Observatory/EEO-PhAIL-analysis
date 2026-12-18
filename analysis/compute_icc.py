"""Per-cell ICC / design effect / effective N for PhAIL and EEO benchmarks."""
import sys, os, collections
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import phail_stats as ps

ROOT = ps.ROOT
OUT = f'{ROOT}/results'
os.makedirs(OUT, exist_ok=True)

# ---------------- PhAIL ----------------
d = ps.load()

def item_vectors(g, tau):
    """One binary vector per episode: item j succeeds if placed by tau (absolute time)."""
    out = []
    for _, r in g.iterrows():
        ts = sorted(r.times)[:r.S]
        y = np.zeros(r.N)
        y[:sum(1 for t in ts if t <= tau)] = 1
        out.append(y)
    return out

rows = []
for (m, o), g in d.groupby(['model', 'object']):
    for tau in (30, 60, 120):
        G = item_vectors(g, tau)
        rho, ncell, N, n0 = ps.icc(G)
        lo, hi = ps.boot_icc(G, reps=2000, seed=7)
        deff = 1 + (n0 - 1) * rho
        p = float(np.mean(np.concatenate(G)))
        rows.append(dict(benchmark='phail-v1.0', model=m, object=o, tau=tau,
                         n_episodes=len(g), items=N, mean_items_per_ep=n0,
                         p_hat=round(p, 4), rho=round(rho, 4),
                         rho_lo=round(lo, 4), rho_hi=round(hi, 4),
                         deff=round(deff, 3), n_eff=round(N / deff, 3),
                         n_eff_episodes=round(N / deff / n0, 3),
                         deff_ratio=round(N / (N / deff), 2)))
ph = pd.DataFrame(rows)

# Guard: the item-clock rate cannot fall as tau grows. A flat step is legitimate --
# it means no successful placement fell inside that window -- but a decrease means a
# row was mis-assembled, which no printed table would catch (check_numbers.py only
# asks whether a printed number traces back to results/, not whether results/ is
# internally consistent).
wide = ph.pivot_table(index=['model', 'object'], columns='tau', values='p_hat')
bad = [(m, o, [wide.loc[(m, o), 30], wide.loc[(m, o), 60], wide.loc[(m, o), 120]])
       for (m, o) in wide.index
       if not wide.loc[(m, o), 30] <= wide.loc[(m, o), 60] <= wide.loc[(m, o), 120]]
if bad:
    raise SystemExit(f"item-clock rate decreases with tau in {len(bad)} cell(s): {bad}")
flat = [(m, o) for (m, o) in wide.index if wide.loc[(m, o), 60] == wide.loc[(m, o), 120]]
print(f"monotone guard: {len(wide)} cells non-decreasing in tau; "
      f"{len(flat)} flat between 60 s and 120 s {flat}")

ph.to_csv(f'{OUT}/phail_icc.csv', index=False)

# same estimator restricted to episodes with reviewed manual annotations
dm = d[d.cohort == 'manual']
rows = []
for (m, o), g in dm.groupby(['model', 'object']):
    for tau in (30, 60):
        G = item_vectors(g, tau)
        rho, ncell, N, n0 = ps.icc(G)
        lo, hi = ps.boot_icc(G, reps=2000, seed=7)
        rows.append(dict(model=m, object=o, tau=tau, n_episodes=len(g), items=N,
                         rho=round(rho, 4), rho_lo=round(lo, 4), rho_hi=round(hi, 4),
                         deff=round(1 + (n0 - 1) * rho, 3), p_hat=round(float(np.mean(np.concatenate(G))), 4)))
pd.DataFrame(rows).to_csv(f'{OUT}/phail_icc_manual.csv', index=False)

# pooled per-model rho (Fisher-z mean over the four object cells), tau=60
def fisher_mean(vals):
    z = np.arctanh(np.clip(vals, 1e-4, 0.999))
    return float(np.tanh(z.mean()))
pool = ph[ph.tau == 60].groupby('model').rho.apply(fisher_mean).rename('rho_pooled')
print(pool)

# ---------------- EEO ----------------
eeo_dir = ps.ROOT  # attempts.csv for the EEO release is vendored under data/
att = pd.read_csv(f'{eeo_dir}/data/eeo-2026-11-30/attempts.csv')
att['y'] = att.score.apply(lambda s: None if pd.isna(s) else (1.0 if float(s) >= 0.999 else 0.0))
att = att.dropna(subset=['y'])
rows = []
for b, g in att.groupby('benchmark'):
    groups = collections.defaultdict(list)
    for _, r in g.iterrows():
        groups[(r.model, r.task, r.scene if pd.notna(r.scene) else '')].append(r.y)
    G = [v for v in groups.values() if len(v) >= 2]
    if len(G) < 2:
        continue
    rho, m, N, n0 = ps.icc(G)
    degenerate = bool(g.y.nunique() == 1)          # every attempt identical: ICC undefined
    deff = 1 + (n0 - 1) * rho
    rows.append(dict(benchmark=b, n_attempts=len(g), n_cells=m,
                     rho=round(rho, 4), rho_defined=not degenerate,
                     mean_cell_size=round(n0, 2), deff_at_mean_size=round(deff, 2),
                     n_eff_at_mean_size=round(n0 / deff, 2),
                     deff_J20=round(1 + 19 * rho, 2), n_eff_J20=round(20 / (1 + 19 * rho), 2),
                     p_hat=round(float(np.mean(g.y)), 4)))
ee = pd.DataFrame(rows)
ee.to_csv(f'{OUT}/eeo_icc.csv', index=False)
print(ee.to_string(index=False))
