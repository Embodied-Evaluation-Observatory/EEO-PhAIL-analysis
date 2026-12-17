"""Translate design effects into episode budgets, with every input exposed.

n_ops = 2 (z_{1-a/2} + z_{1-b})^2 p(1-p) / delta^2   (independent operations per arm)
n_episodes = n_ops * deff / J,  deff = 1 + (J-1) rho
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy import stats as sps
import phail_stats as ps

RES = f'{ps.ROOT}/results'
icc = pd.read_csv(f'{RES}/phail_icc.csv')
Z = sps.norm.ppf(0.975) + sps.norm.ppf(0.8)
rows = []
for tau in (30, 60):
    sub = icc[icc.tau == tau]
    for r in sub.itertuples():
        p, rho, J = r.p_hat, r.rho, r.mean_items_per_ep
        deff = 1 + (J - 1) * rho
        n_ops = 2 * Z ** 2 * p * (1 - p) / 0.05 ** 2
        rows.append(dict(tau=tau, model=r.model, object=r.object, p_hat=round(p, 3),
                         rho=round(rho, 3), J=round(J, 2), deff=round(deff, 2),
                         n_ops_per_arm=int(round(n_ops)),
                         episodes_if_independent=int(round(n_ops / J)),
                         episodes_with_deff=int(round(n_ops * deff / J))))
b = pd.DataFrame(rows)
b.to_csv(f'{RES}/budget.csv', index=False)
for tau in (30, 60):
    s = b[b.tau == tau]
    print(f'tau={tau}: episodes median {s.episodes_with_deff.median()} '
          f'range {s.episodes_with_deff.min()}-{s.episodes_with_deff.max()}; '
          f'if-independent median {s.episodes_if_independent.median()} '
          f'p range {s.p_hat.min()}-{s.p_hat.max()}')
print(b[b.tau == 60].to_string(index=False))
