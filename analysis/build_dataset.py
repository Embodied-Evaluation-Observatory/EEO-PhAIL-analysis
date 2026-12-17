"""Build a per-episode table for PhAIL v1.0 with per-operation success times.

Sources (all inside the public phail-paper repo / dataset mirror):
  out/release_classifier/episode_summary.csv  -- operator ground truth (S of N)
  build/markup/annotations/**/*.json          -- reviewed manual place timestamps
  out/release_classifier/candidates.jsonl     -- auto classifier successes (ts_s)

Output: analysis/phail_episodes.csv
"""
import json, glob, os, re
import pandas as pd

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = f'{ROOT}/data/phail-paper'
OUT = f'{ROOT}/analysis/phail_episodes.csv'

# ---- manual annotations -------------------------------------------------
ann = {}
for p in glob.glob(f'{REPO}/build/markup/annotations/**/*.json', recursive=True):
    rel = os.path.relpath(p, f'{REPO}/build/markup/annotations')
    src = rel.split('/')[0]
    tail = '/'.join(rel.split('/')[-3:])            # <model dir>/<a>/<b>.json
    a, b = tail.split('/')[-2], tail.split('/')[-1].replace('.json', '')
    d = json.load(open(p))
    if not d.get('reviewed'):
        continue
    key = f'{a}/{b}'
    # last write wins for both inference and teleop trees; they do not collide on ids
    ann[key] = d

# ---- classifier candidates ---------------------------------------------
succ = {}
fail = {}
with open(f'{REPO}/out/release_classifier/candidates.jsonl') as f:
    for line in f:
        r = json.loads(line)
        key = r['rel_path']
        v = (r.get('features') or {}).get('verdict')
        if v == 'success':
            succ.setdefault(key, []).append(float(r['ts_s']))
        elif v == 'failure':
            fail[key] = fail.get(key, 0) + 1

rows = []
ep = pd.read_csv(f'{REPO}/out/release_classifier/episode_summary.csv')
for _, r in ep.iterrows():
    if r.object == 'USB-C Boxes':          # 5th internal object, outside the published 4-object protocol
        continue
    key = r.rel_path
    a = ann.get(key, {})
    manual = sorted(float(t) for t in (a.get('place_timestamps_s') or []))
    if a:
        times, cohort = manual, 'manual'
    elif int(r.S) == 0:
        times, cohort = [], 'auto_zero'
    else:
        times, cohort = sorted(succ.get(key, []))[: int(r.S)], 'auto'
    rows.append(dict(
        model=r.model_slug, object=r.object, outcome=r.outcome,
        N=int(r.N), S=int(r.S), duration_s=float(r.duration_s),
        n_times=len(times), n_fail_cand=fail.get(key, 0),
        cohort=cohort, place_ts='|'.join(f'{t:.3f}' for t in times),
        rel_path=key))
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(df.shape)
print(df.groupby(['cohort']).size())
print(df.groupby(['model','object']).size().unstack())
print('S vs n_times consistency:', (df.S == df.n_times).mean())
print(df[df.S != df.n_times][['model','object','outcome','S','N','n_times','cohort']].head(10).to_string())
