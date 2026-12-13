"""Qualitative figure: what each sampling policy returns, seen from the rear (held-out view +180° from the input).

Columns: input image | a typical single sample (the seed with the median CD-L2 of the 16) | cascade 16 → 4 |
full best-of-16 (R_full) | best of 16 by GT | GT. Renders are the GT-aligned textured renders of the evaluation
(FeasibilityCheck eval/lowcfg/renders/<obj>/seed_XX_heldout_03.png). Picks are from cascade/picks (CV repeat 0).
Rows, by a fixed rule on the relative CD reduction of cascade 16 → 4 over the median seed:
  one object per category at that category's 90th percentile (clear successes, not the most extreme),
  the object at the overall median (typical case), and the object with the largest increase (worst failure).
Output: Reports/final/figures/qualitative.{pdf,png}
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
REN = os.path.join(ROOT, 'FeasibilityCheck', 'outputs', 'eval', 'lowcfg', 'renders')
GT = os.path.join(ROOT, 'FeasibilityCheck', 'data', 'gt')
EV = os.path.join(ROOT, 'FeasibilityCheck', 'outputs', 'eval', 'lowcfg', 'results.csv')
OUT = os.path.join(ROOT, 'Reports', 'final', 'figures')
INK, MUTED = '#1f1f1e', '#6b6a64'


def white_rgb(p):
    im = Image.open(p)
    if im.mode == 'RGBA':
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert('RGB').resize((256, 256)))


def bbox(imgs, pad=8):
    m = np.any([np.any(i < 245, axis=2) for i in imgs], axis=0)
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    s = max(y1 - y0, x1 - x0) // 2 + pad
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    return max(cy - s, 0), min(cy + s, 256), max(cx - s, 0), min(cx + s, 256)


def main():
    ev = pd.read_csv(EV)
    cd = ev.pivot(index='object', columns='seed', values='cd_l2')
    cat = ev.drop_duplicates('object').set_index('object').category
    rows = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(HERE, 'outputs', 'results_v2', 'cascade', 'picks',
                                                                     'rows_r0_f*.csv'))])
    pick = lambda p, N, m: rows[(rows.policy == p) & (rows.N == N) & (rows.m == m)].set_index('object').sel_ids  # noqa: E731
    casc, full = pick('cascade_R', 16, 4).astype(int), pick('full_bestof', 16, 16).astype(int)
    objs = sorted(casc.index)
    med = {o: int(np.argsort(cd.loc[o].values)[7]) for o in objs}     # median of 16 (lower middle)
    rel = pd.Series({o: 1 - cd.loc[o, casc[o]] / cd.loc[o, med[o]] for o in objs})
    chosen = []
    for c in ['hidden_back', 'symmetric', 'thin_parts']:
        r = rel[[o for o in objs if cat[o] == c]].sort_values()
        chosen.append((r.index[int(round(0.9 * (len(r) - 1)))], c.replace('_', '-') + ', 90th pct'))
    r = rel.sort_values()
    chosen.append((r.index[len(r) // 2], 'median case'))
    chosen.append((r.index[0], 'worst case'))

    cols = ['input image', 'typical sample\n(median of 16)', 'cascade 16→4', 'best-of-16\n(R_full)',
            'best of 16\n(GT pick)', 'ground truth']
    plt.rcParams.update({'font.family': 'serif'})
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(5.5, 0.95 * len(chosen) + 0.3))
    for i, (o, why) in enumerate(chosen):
        seeds = [None, med[o], casc[o], full[o], int(cd.loc[o].values.argmin()), None]
        imgs = [white_rgb(os.path.join(GT, o, 'input.png'))]
        imgs += [white_rgb(os.path.join(REN, o, f'seed_{s:02d}_heldout_03.png')) for s in seeds[1:5]]
        imgs += [white_rgb(os.path.join(REN, o, 'gt_heldout_03.png'))]
        y0, y1, x0, x1 = bbox(imgs[1:])
        a0, a1, b0, b1 = bbox(imgs[:1])
        for j, (ax, im) in enumerate(zip(axes[i], imgs)):
            ax.imshow(im[a0:a1, b0:b1] if j == 0 else im[y0:y1, x0:x1])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if seeds[j] is not None:
                ax.text(0.5, 0.0, f'{cd.loc[o, seeds[j]] * 1e4:.1f}', transform=ax.transAxes, ha='center',
                        va='top', fontsize=6, color=INK)
            if i == 0:
                ax.set_title(cols[j], fontsize=6.5, color=INK)
        axes[i][0].set_ylabel(f'{o}\n({why})', fontsize=5.5, color=MUTED, rotation=0, ha='right', va='center',
                              labelpad=4)
    fig.text(0.99, 0.003, 'Rear view (+180° from the input); numbers: CD-L2 ×10⁻⁴', ha='right', fontsize=5.5,
             color=MUTED)
    fig.tight_layout(h_pad=0.5, w_pad=0.2)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'qualitative.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT, 'qualitative.png'), dpi=220, bbox_inches='tight')
    print(chosen)


if __name__ == '__main__':
    main()
