import os, sys, shutil
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import phail_stats as ps

ROOT = ps.ROOT; RES = f'{ROOT}/results'; FIG = f'{ROOT}/figures'; FIG2 = f'{ROOT}/paper/figures'
os.makedirs(FIG, exist_ok=True); os.makedirs(FIG2, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 300, 'savefig.bbox': 'tight'})

icc = pd.read_csv(f'{RES}/phail_icc.csv')
clock = pd.read_csv(f'{RES}/clock_icc.csv')
pool = pd.read_csv(f'{RES}/pooled_rho.csv')
dc = pd.read_csv(f'{RES}/discernibility_clock.csv')
dd = pd.read_csv(f'{RES}/discernibility_b999.csv')

# ---------- F1: saturation, three clocks ----------
fig, ax = plt.subplots(figsize=(4.2, 3.0))
J = np.arange(1, 41)
for rho, lab, c in [(0.198, 'item clock ($\\rho=0.20$)', '#1f77b4'),
                    (0.284, 'interval clock ($\\rho=0.28$)', '#ff7f0e'),
                    (0.68, 'raw interval time ($\\rho=0.68$)', '#d62728')]:
    ax.plot(J, J / (1 + (J - 1) * rho), label=lab, color=c, lw=1.6)
    ax.axhline(1 / rho, color=c, ls=':', lw=0.8)
ax.set_xlabel('trials per cluster $J$')
ax.set_ylabel('effective independent trials $n_{\\mathrm{eff}}=J/\\mathrm{deff}$')
ax.set_ylim(0, 6)
ax.legend(frameon=False, fontsize=6.8, loc='lower right')
ax.set_title('Effective sample size saturates at $1/\\rho$', fontsize=9)
fig.savefig(f'{FIG}/fig1_saturation.png'); plt.close(fig)

# ---------- F2: per-cell rho heatmap ----------
p60 = icc[icc.tau == 60].pivot(index='model', columns='object', values='rho')
p60 = p60.reindex(['openpi', 'groot', 'act', 'smolvla'])[['Batteries', 'Scissors', 'Towels', 'Wooden spoons']]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
im = ax.imshow(p60.values, cmap='YlOrRd', vmin=0, vmax=0.4, aspect='auto')
ax.set_xticks(range(4)); ax.set_xticklabels(p60.columns, rotation=20, fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(['OpenPI π0.5', 'GR00T N1.6', 'ACT', 'SmolVLA'], fontsize=8)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{p60.values[i,j]:.2f}', ha='center', va='center', fontsize=8,
                color='white' if p60.values[i, j] > 0.28 else 'black')
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('item-level ICC $\\rho$', fontsize=8)
ax.set_title('PhAIL v1.0: per-(model, object) operation ICC', fontsize=9)
fig.savefig(f'{FIG}/fig2_phail_icc.png'); plt.close(fig)

# ---------- F3: rho by threshold, four readings ----------
fig, ax = plt.subplots(figsize=(4.8, 3.3))
taus = np.array([30, 60, 120])
for key, lab, c, mk in [('rho_item', 'item clock, episodes', '#1f77b4', 'o'),
                        ('rho_op', 'interval clock, episodes', '#ff7f0e', 's')]:
    m = clock.groupby('tau')[key].mean().reindex(taus)
    ax.plot(taus, m.values, marker=mk, color=c, lw=1.5, ms=4, label=lab)
m = pool.set_index('tau').rho.reindex(taus)
ax.plot(taus, m.values, marker='^', color='#55a868', lw=1.5, ms=4,
        label='item clock, cells as clusters')
ax.axhspan(0.66, 0.71, color='#d62728', alpha=0.15, lw=0)
ax.text(31, 0.72, 'raw interval time (PhAIL app. H)', fontsize=6.5, color='#8c2b2b')
ax.set_xlabel('threshold $\\tau$ (s)'); ax.set_ylabel('intraclass correlation $\\rho$')
ax.set_xticks(taus); ax.set_xlim(20, 132); ax.set_ylim(0, 0.82)
fig.legend(frameon=False, fontsize=6.8, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.01),
           handlelength=1.4, columnspacing=1.2)
ax.set_title('One benchmark, four estimands', fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(f'{FIG}/fig3_icc.png'); plt.close(fig)

# ---------- F4: detection rate, item clock vs macro-KS ----------
close = ['groot vs act', 'openpi vs act', 'openpi vs groot']
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), sharey=True)
c = {'binary30': '#c7c7c7', 'binary60': '#8c8c8c', 'binary120': '#4d4d4d', 'ks': '#d62728'}
L = {'binary30': r'$F(30\,\mathrm{s})$, item clock', 'binary60': r'$F(60\,\mathrm{s})$, item clock',
     'binary120': r'$F(120\,\mathrm{s})$, item clock', 'ks': r'macro-KS, $B=999$ (one draw)'}
for ax, title, pairs in [(axes[0], '(a) all six pairs', None), (axes[1], '(b) three close pairs', close)]:
    for k, mk in [('binary30', 'o'), ('binary60', 's'), ('binary120', 'D'), ('ks', '^')]:
        sub = dd
        if pairs is not None:
            sub = sub[sub.pair.isin(pairs)]
        m = sub.groupby('N')[k].mean()
        ax.plot(m.index, m.values, marker=mk, ms=3.2, lw=1.3, color=c[k], label=L[k])
    ax.axhline(0.8, color='k', ls='--', lw=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('episodes per cell, $N$'); ax.set_ylim(0, 1.06); ax.set_xlim(5, 62)
axes[0].set_ylabel('detection rate at $\\alpha=0.05$')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=6.8, ncol=4, loc='lower center',
           bbox_to_anchor=(0.5, -0.02), handlelength=1.4, columnspacing=1.4)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f'{FIG}/fig4_discernibility.png', dpi=300); plt.close(fig)

for f in ('fig1_saturation', 'fig2_phail_icc', 'fig3_icc', 'fig4_discernibility'):
    shutil.copy(f'{FIG}/{f}.png', f'{FIG2}/{f}.png')
print('figures written to', FIG, 'and', FIG2)
