"""PhAIL v1.0 statistics used by the EEO audit paper.

Reimplements only what the audit needs, from the public paper repo:
  - episode_to_T_pairs (inter-operation time + right-censored tail + hard-failure ghosts)
  - Kaplan-Meier / F(t)
  - one-way ANOVA ICC(1) on per-operation binary outcomes, clustered by episode
  - cell-level bootstrap CI for ICC (resampling episodes)
"""
from __future__ import annotations
import numpy as np, pandas as pd

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MULTI_GRIP = 0.3


def load():
    d = pd.read_csv(f'{ROOT}/analysis/phail_episodes.csv')
    d['times'] = d.place_ts.fillna('').apply(lambda s: [float(x) for x in s.split('|') if x])
    d['outcome'] = d.outcome.fillna('')
    return d


def t_pairs(times, duration, total_items, n_inf=0):
    """(T, event) pairs, per PhAIL build/stats.py episode_to_T_pairs."""
    out = []
    if not times:
        if total_items > 0:
            out.append((duration, 0))
    else:
        prev = 0.0; last = None
        for p in sorted(times):
            if last is not None and (p - last) < MULTI_GRIP:
                out.append((0.0, 1))
            else:
                out.append((p - prev, 1)); prev = p
            last = p
        if len(times) < total_items and last is not None and duration - last > 0:
            out.append((duration - last, 0))
    for _ in range(int(n_inf)):
        out.append((float('inf'), 1))
    return out


def icc(groups):
    """EEO one-way ANOVA ICC(1); groups = per-episode outcome vectors (unequal length ok)."""
    g = [x for x in groups if len(x) >= 2]
    m = len(g); N = sum(len(x) for x in g)
    if m < 2 or N <= m:
        return 0.0, m, N, 0.0
    gm = sum(sum(x) for x in g) / N
    msw = sum(sum((v - sum(x) / len(x)) ** 2 for v in x) for x in g) / (N - m)
    msb = sum(len(x) * (sum(x) / len(x) - gm) ** 2 for x in g) / (m - 1)
    n0 = (N - sum(len(x) ** 2 for x in g) / N) / (m - 1)
    den = msb + (n0 - 1) * msw
    rho = max(0.0, (msb - msw) / den) if den > 0 else 0.0
    return min(1.0, rho), m, N, n0


def boot_icc(groups, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(groups); vals = []
    for _ in range(reps):
        pick = rng.integers(0, m, m)
        vals.append(icc([groups[i] for i in pick])[0])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cell_ops(df, tau):
    """Per-episode operation-level binary vectors y = 1[T <= tau] for a cell."""
    out = []
    for _, r in df.iterrows():
        n_inf = int(r.n_fail_cand) + (1 if r.outcome == 'Safety' else 0)
        tp = t_pairs(r.times, r.duration_s, r.N, n_inf)
        out.append(np.array([1.0 if t <= tau else 0.0 for t, e in tp]))
    return out


def ft(times_all):
    """F(t) at 30/60/120 from pooled T pairs (denominator = all pairs incl censored/ghost)."""
    t = np.array([t for t, e in times_all])
    return {tau: float(np.mean(t <= tau)) for tau in (30, 60, 120)}


def km_curve(pairs, grid):
    """Kaplan-Meier F(t) on a fixed grid from (T, event) pairs; ghost T=inf handled."""
    t = np.array([p[0] for p in pairs], float)
    e = np.array([p[1] for p in pairs], float)
    if len(t) == 0:
        return np.zeros_like(grid)
    order = np.argsort(t); t = t[order]; e = e[order]
    u, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    d = np.zeros(len(u)); np.add.at(d, inv, e)
    n_risk = len(t) - np.concatenate([[0], np.cumsum(cnt)[:-1]])
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(n_risk > 0, 1 - d / n_risk, 1.0)
    S = np.cumprod(frac)
    idx = np.searchsorted(u, grid, side='right') - 1
    F = np.where(idx >= 0, 1 - np.where(idx >= 0, S[np.clip(idx, 0, len(S) - 1)], 1.0), 0.0)
    return F


def macro_ks_distance(arm_a, arm_b, grid):
    """Mean over the four objects of sup_t |F_a - F_b|."""
    Ds = [float(np.max(np.abs(km_curve(a, grid) - km_curve(b, grid)))) for a, b in zip(arm_a, arm_b)]
    return float(np.mean(Ds))
