"""Trial-in-task ICC for RoboTwin 2.0, from its two published per-task tables.

RoboTwin releases per-task success rates (50 tasks, 100 rollouts per cell) but
not per-episode outcomes, so the ICC cannot be estimated from the artifact; it
can be estimated from the published aggregates by a two-moment decomposition,
which is the ANOVA estimator of §3.1 written for one-way data with equal n:

    MSB = n * Var(p_j)                  (n = rollouts per task, ddof = 1)
    MSW = n/(n-1) * mean_j p_j(1-p_j)
    rho = (MSB - MSW) / (MSB + (n-1) MSW)

Two sources, same nesting (rollout in task), 100 rollouts per cell:
  Appendix K  (data/robotwin_appendixK.csv): 50 tasks x 5 policies x {clean, randomized}
  Appendix L  (data/robotwin_appendixL.csv): 50 tasks x 5 embodiments x {1.0, 2.0}

Appendix L is an independent replication of the same computation on a different
axis: it is data-generation success per embodiment, not policy success.

Rounding: published rates are whole percent, which adds ~8e-5 to Var(p_j) and
is negligible against the observed 0.03-0.13. Two randomized strata have base
rates under 0.05 (ACT 0.017, DP 0.006); both are floor-limited and are reported
but not relied on -- the pooled value with them and without them differs by
under 0.01.

Writes results/robotwin_task_icc.csv and prints the numbers the paper quotes.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import phail_stats as ps

RES = f'{ps.ROOT}/results'; DATA = f'{ps.ROOT}/data'
N = 100          # rollouts per (policy, task) cell, both tables
B = 2000         # task bootstrap replicates
SEED = 20261207


def ms(p):
    """MSB, MSW for one stratum of equal-size clusters."""
    p = np.asarray(p, float)
    msb = N * p.var(ddof=1)
    msw = N / (N - 1) * (p * (1 - p)).mean()
    return msb, msw


def rho_from(msb, msw):
    den = msb + (N - 1) * msw
    # a stratum in which every task sits at 0 % (or 100 %) has no variance left:
    # rho is undefined there rather than infinite, so it is dropped, not clipped
    return np.nan if den == 0 else (msb - msw) / den


def pooled(M):
    """M: tasks x strata matrix of rates. Equal weight per stratum."""
    num = den = 0.0
    for s in range(M.shape[1]):
        msb, msw = ms(M[:, s])
        num += msb - msw
        den += msb + (N - 1) * msw
    return num / den


def load(path, level_col):
    df = pd.read_csv(path)
    df['p'] = df.success_pct / 100
    return df


K = load(f'{DATA}/robotwin_appendixK.csv', 'setting')
L = load(f'{DATA}/robotwin_appendixL.csv', 'pipeline')


def matrix(df, cols):
    wide = df.pivot_table(index='task', columns=cols, values='p')
    return wide.to_numpy(float), ['-'.join(map(str, c)) if isinstance(c, tuple) else str(c)
                                 for c in wide.columns]


MK, ck = matrix(K, ['policy', 'setting'])
ML, cl = matrix(L, ['embodiment', 'pipeline'])

rows = []
for tag, M, cols in [('K', MK, ck), ('L', ML, cl)]:
    for s, name in enumerate(cols):
        msb, msw = ms(M[:, s])
        rows.append(['RoboTwin-2.0 ' + tag, name, len(M[:, s]), f'{M[:, s].mean():.3f}',
                     f'{rho_from(msb, msw):.3f}', f'{N * M[:, s].mean() * (1 - M[:, s].mean()):.3f}'])
pooledK, pooledL = pooled(MK), pooled(ML)


def fz(M):
    """Fisher-z average of the per-stratum estimates (reported as a cross-check only)."""
    rr = np.array([rho_from(*ms(M[:, s])) for s in range(M.shape[1])])
    rr = np.clip(rr, -0.999, 0.999)          # keep arctanh finite; NaNs pass through
    return float(np.tanh(np.nanmean(np.arctanh(rr))))


pooledK_z = fz(MK)

# task bootstrap: resample the 50 tasks jointly across strata
rng = np.random.default_rng(SEED)
bK, bL = [], []
for _ in range(B):
    idx = rng.integers(0, MK.shape[0], MK.shape[0])
    bK.append(pooled(MK[idx]))
    bL.append(pooled(ML[idx]))
ci = lambda b: (np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5))

# Fisher-z cross-check, bootstrapped the same way (clipped, since a stratum can
# return rho at the boundary when every task is at 0 % or 100 %)
bz = []
for _ in range(B):
    idx = rng.integers(0, MK.shape[0], MK.shape[0])
    bz.append(fz(MK[idx]))

easy = [s for s, c in enumerate(ck) if c.endswith('Easy')]
hard = [s for s, c in enumerate(ck) if c.endswith('Hard')]
rho_easy, rho_hard = pooled(MK[:, easy]), pooled(MK[:, hard])

deff = 1 + (N - 1) * pooledK
summary = [
    ['pooled K (10 policy/setting strata)', '', 500, '', f'{pooledK:.3f}', f'[{ci(bK)[0]:.2f}, {ci(bK)[1]:.2f}]'],
    ['pooled L (10 embodiment/pipeline strata)', '', 500, '', f'{pooledL:.3f}', f'[{ci(bL)[0]:.2f}, {ci(bL)[1]:.2f}]'],
]
out = pd.DataFrame(summary + rows, columns=['scope', 'stratum', 'tasks', 'p_bar', 'rho', 'extra'])
out.to_csv(f'{RES}/robotwin_task_icc.csv', index=False)

# single-row summary of everything the manuscript quotes, so the text cannot drift
kv = {
    'rho_k': f'{pooledK:.3f}', 'rho_k_lo': f'{ci(bK)[0]:.2f}', 'rho_k_hi': f'{ci(bK)[1]:.2f}',
    'rho_l': f'{pooledL:.3f}', 'rho_l_lo': f'{ci(bL)[0]:.2f}', 'rho_l_hi': f'{ci(bL)[1]:.2f}',
    'rho_min': f'{min(float(r[4]) for r in rows if r[0].endswith("K")):.2f}',
    'rho_max': f'{max(float(r[4]) for r in rows if r[0].endswith("K")):.2f}',
    'rho_clean': f'{rho_easy:.3f}', 'rho_rand': f'{rho_hard:.3f}',
    'deff_100': f'{deff:.1f}', 'neff_cell': f'{N/deff:.1f}', 'neff_suite': f'{50*N/deff:.0f}',
    # corrected framing: what one task contributes to the 50-task suite mean
    'share_of_cell': f'{(N/deff)/N:.2f}', 'sat_task': f'{1/pooledK:.1f}',
    'rho_z': f'{pooledK_z:.3f}', 'rho_z_lo': f'{ci(bz)[0]:.2f}', 'rho_z_hi': f'{ci(bz)[1]:.2f}',
}
pd.DataFrame([kv]).to_csv(f'{RES}/robotwin_summary.csv', index=False)

print(f'pooled K rho={pooledK:.3f} CI [{ci(bK)[0]:.3f}, {ci(bK)[1]:.3f}]')
print(f'pooled L rho={pooledL:.3f} CI [{ci(bL)[0]:.3f}, {ci(bL)[1]:.3f}]')
print(f'clean={rho_easy:.3f} randomised={rho_hard:.3f}')
print('per stratum K (policy-setting): ' + ', '.join(f'{c}={r:.3f}' for c, r in
      zip(ck, [float(r[4]) for r in rows if r[0].endswith('K')])))
print('per stratum L (embodiment-pipeline): ' + ', '.join(f'{c}={r:.3f}' for c, r in
      zip(cl, [float(r[4]) for r in rows if r[0].endswith('L')])))
print(f'Fisher-z average of the ten policy strata: {pooledK_z:.3f} [{ci(bz)[0]:.3f}, {ci(bz)[1]:.3f}]')
print(f'one task contributes {N/deff:.2f} rollout-equivalents to the suite ({((N/deff)/N):.2f} of its count), '
      f'saturating at 1/rho = {1/pooledK:.2f}')
print(f'deff at J=100: {deff:.1f}; n_eff per task-cell (not the right unit) {N/deff:.1f}; '
      f'suite of {50*N} rollouts: {50*N/deff:.0f} effective')
print(f'floor strata: ACT-Hard {MK[:, ck.index("ACT-Hard")].mean():.3f}, '
      f'DP-Hard {MK[:, ck.index("DP-Hard")].mean():.3f}; '
      f'pooled without them {pooled(MK[:, [s for s, c in enumerate(ck) if s not in (ck.index("ACT-Hard"), ck.index("DP-Hard"))]]):.3f}')
