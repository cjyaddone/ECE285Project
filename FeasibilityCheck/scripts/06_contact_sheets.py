"""Contact sheets: GT + all K aligned samples, rendered from the input view (top row) and the rear view (bottom row).

Default selection: largest oracle gap, smallest oracle gap (gap/floor CD-L2), and one symmetric object.
Best seed (by CD-L2) is boxed green, worst red. Writes outputs/contact_sheets/<condition>_<short>.png.
"""
import argparse
import os
import sys

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilot.common import EVAL_DIR, OUT

TILE = 200
LABEL_H = 34


def font(size):
    for name in ('arial.ttf', 'DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def shared_square_crop(tiles, pad=0.06):
    """One square crop box covering the non-white pixels of all tiles, so every tile in a row keeps the same scale."""
    boxes = [ImageOps.invert(t).getbbox() for t in tiles]
    boxes = [b for b in boxes if b]
    if not boxes:
        return (0, 0) + tiles[0].size
    l, t = min(b[0] for b in boxes), min(b[1] for b in boxes)
    r, b = max(b[2] for b in boxes), max(b[3] for b in boxes)
    W, H = tiles[0].size
    side = min(max(r - l, b - t) * (1 + 2 * pad), W, H)
    cx, cy = (l + r) / 2, (t + b) / 2
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    return (x0, y0, x0 + int(side), y0 + int(side))


def sheet(cond, obj, df):
    g = df[df.object == obj].sort_values('seed')
    rdir = os.path.join(EVAL_DIR, cond, 'renders', obj)
    best, worst = g.loc[g.cd_l2.idxmin(), 'seed'], g.loc[g.cd_l2.idxmax(), 'seed']
    cols = ['gt'] + list(g.seed)
    W, H = TILE * len(cols), 2 * (TILE + LABEL_H) + 40
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    d.text((8, 8), f'{obj} [{cond}]  top: input view   bottom: rear view (+180 deg)   label: seed / CD-L2 x1e3 / '
                   f'held-out LPIPS   green = best CD, red = worst CD', fill='black', font=font(18))
    for row, view in enumerate(['input', 'heldout_03']):
        y = 40 + row * (TILE + LABEL_H)
        tiles = [Image.open(os.path.join(rdir, f'gt_{view}.png' if s == 'gt' else f'seed_{s:02d}_{view}.png'))
                 .convert('RGB') for s in cols]
        box = shared_square_crop(tiles)
        for c, (s, tile) in enumerate(zip(cols, tiles)):
            x = c * TILE
            im.paste(tile.crop(box).resize((TILE, TILE), Image.LANCZOS), (x, y))
            if s == 'gt':
                label = 'GT'
            else:
                r = g[g.seed == s].iloc[0]
                label = f's{s}  {r.cd_l2 * 1e3:.2f}  {r.heldout_lpips:.3f}'
                if s in (best, worst):
                    d.rectangle([x + 1, y + 1, x + TILE - 2, y + TILE - 2], outline='green' if s == best else 'red',
                                width=4)
            d.text((x + 6, y + TILE + 6), label, fill='black', font=font(15))
    out = os.path.join(OUT, 'contact_sheets')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f'{cond}_{obj}.png')
    im.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='default')
    ap.add_argument('--objects', nargs='*', help='override automatic selection')
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(EVAL_DIR, args.condition, 'results.csv'))
    if args.objects:
        objs = args.objects
    else:
        t = pd.read_csv(os.path.join(EVAL_DIR, args.condition, 'per_object_summary.csv'))
        t = t.sort_values('ratio_gap_cd_l2', ascending=False)
        objs = [t.object.iloc[0], t.object.iloc[-1]]
        sym = [o for o in t[t.category == 'symmetric'].object if o not in objs]
        objs += sym[:1]
    for o in objs:
        print('wrote', sheet(args.condition, o, df))


if __name__ == '__main__':
    main()
