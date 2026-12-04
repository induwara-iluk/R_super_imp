"""Lesion Dice change vs the baseline (paired over the 50 test CTs), with 95 % bootstrap CI.
usage: python fig_vs_baseline.py <run3 dir> <out png> <out csv>"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

RUN, OUT, CSV = sys.argv[1:4]
c = pd.read_csv(f'{RUN}/analysis2/per_case.csv'); c = c[c.split == 'test']
P = c.pivot(index='case', columns='model', values='dice_lesion')
NAMES = [('volume', 'Volume Loss', 'run 2'), ('volume_ball', 'Volume + Ball Loss', 'run 2'),
         ('volume_H', 'Volume Loss + healthy CTs', 'run 3'), ('localvol', 'Local volume loss', 'run 3'),
         ('localvol_H', 'Local volume loss + healthy CTs', 'run 3')]
rng = np.random.default_rng(0)
rows = []
for m, name, run in NAMES:
    d = (P[m] - P['baseline']).values
    bs = np.array([rng.choice(d, len(d)).mean() for _ in range(10000)])
    rows.append(dict(model=m, name=name, run=run, diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     better=int((d > 0).sum()), worse=int((d < 0).sum()), p=wilcoxon(P[m], P['baseline']).pvalue))
R = pd.DataFrame(rows); R.to_csv(CSV, index=False); print(R.round(3).to_string())

INK, MUTED, BG, GRID = '#331B0D', '#8C7753', '#FAF7F0', '#E3DCCD'
SIG, NS = '#2F6FE0', '#A39B8B'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': INK})
fig, ax = plt.subplots(figsize=(13, 4.6), dpi=200)
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
y = np.arange(len(R))[::-1]
for yi, r in zip(y, R.itertuples()):
    col = SIG if r.lo > 0 else NS
    ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=2, solid_capstyle='round')
    ax.plot(r.diff, yi, 'o', ms=10, color=col, markeredgecolor=BG, markeredgewidth=2)
    ax.text(0.062, yi, f'{r.diff:+.3f}   ({r.better} better, {r.worse} worse)', va='center',
            fontsize=13, color=INK)
ax.axvline(0, color=INK, lw=1.2)
ax.set_yticks(y); ax.set_yticklabels([f'{r.name}  ({r.run})' for r in R.itertuples()])
ax.set_xlim(-0.03, 0.115); ax.set_xticks([-0.02, 0, 0.02, 0.04, 0.06])
ax.set_xlabel('Lesion Dice change vs baseline (95 % CI, 50 test CTs)', color=MUTED, fontsize=13)
ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(GRID); ax.tick_params(axis='y', length=0)
ax.set_title('blue = whole 95 % interval above 0', fontsize=12, color=MUTED, loc='left')
fig.tight_layout(); fig.savefig(OUT, facecolor=BG)
print('saved', OUT)
