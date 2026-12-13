"""Aggregate outputs/eval/<condition>/ into summary tables + verdict (outputs/summary.md, outputs/results.csv).

Oracle definitions (per object, per metric, over the K seeds):
  E[random] = mean over seeds; best/worst = best/worst seed by that same metric; gap = |E[random] - best|.
Alignment noise floor = mean residual of GT copies (random rotation, scale, jitter, resampling) aligned back to GT.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pilot.common import EVAL_DIR, OUT

RATIO_PROCEED = 3.0


def gpu_name():
    """GPU of the machine running the summary (generation and evaluation are expected to run on the same one)."""
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return 'this GPU'


def per_object_table(df, infos):
    rows = []
    for obj, g in df.groupby('object', sort=False):
        info = infos[obj]
        nf = info['noise_floor']
        r = {'object': obj, 'category': g['category'].iloc[0], 'K': len(g)}
        for m, lower_better in [('cd_l2', True), ('cd_l1', True), ('fscore', False), ('heldout_lpips', True),
                                ('heldout_iou', False)]:
            v = g[m].astype(float)
            best, worst = (v.min(), v.max()) if lower_better else (v.max(), v.min())
            r[f'{m}_mean'], r[f'{m}_best'], r[f'{m}_worst'] = v.mean(), best, worst
            r[f'{m}_gap'] = abs(v.mean() - best)
            r[f'{m}_best_seed'] = int(g.loc[v.idxmin() if lower_better else v.idxmax(), 'seed'])
        r['floor_cd_l2'], r['floor_cd_l1'] = nf['cd_l2'], nf['cd_l1']
        r['floor_cd_l2_max'] = info['noise_floor_max']['cd_l2']
        r['sampling_floor_cd_l2'] = info['sampling_floor']['cd_l2']
        r['floor_fscore_loss'] = 1 - nf['fscore']
        r['floor_lpips'] = nf['heldout_lpips']
        r['floor_rot_err_deg_median'] = float(np.median([t['rot_err_deg'] for t in info['noise_floor_trials']]))
        r['ratio_gap_cd_l2'] = r['cd_l2_gap'] / nf['cd_l2']
        r['ratio_gap_cd_l1'] = r['cd_l1_gap'] / nf['cd_l1']
        r['ratio_gap_lpips'] = r['heldout_lpips_gap'] / nf['heldout_lpips']
        # spec'd floor trials that landed in a flipped basin (CD > 3x the sampling-only floor)
        r['floor_n_flipped'] = int(sum(t['cd_l2'] > 3 * info['sampling_floor']['cd_l2']
                                       for t in info['noise_floor_trials']))
        r['floor_n_trials'] = len(info['noise_floor_trials'])
        up = info.get('noise_floor_upright')   # supplementary floor from 04b_upright_floor.py
        r['floor_up_cd_l2'] = up['cd_l2'] if up else np.nan
        r['floor_up_cd_l1'] = up['cd_l1'] if up else np.nan
        r['floor_up_lpips'] = up['heldout_lpips'] if up else np.nan
        r['floor_up_cd_l2_max'] = info['noise_floor_upright_max']['cd_l2'] if up else np.nan
        r['floor_up_rot_err_max'] = info['noise_floor_upright_max']['rot_err_deg'] if up else np.nan
        r['ratio_gap_cd_l2_up'] = r['cd_l2_gap'] / r['floor_up_cd_l2']
        r['ratio_gap_cd_l1_up'] = r['cd_l1_gap'] / r['floor_up_cd_l1']
        r['ratio_gap_lpips_up'] = r['heldout_lpips_gap'] / r['floor_up_lpips']
        r['pairwise_cd_l2_mean'] = float(g['mean_pairwise_cd_l2'].mean())
        r['pairwise_cd_l1_mean'] = float(g['mean_pairwise_cd_l1'].mean())
        r['ratio_pairwise_cd_l2'] = r['pairwise_cd_l2_mean'] / nf['cd_l2']
        r['ratio_pairwise_cd_l1'] = r['pairwise_cd_l1_mean'] / nf['cd_l1']
        r['ratio_pairwise_cd_l2_up'] = r['pairwise_cd_l2_mean'] / r['floor_up_cd_l2']
        r['input_iou_mean'], r['input_iou_std'] = g['input_iou'].mean(), g['input_iou'].std(ddof=0)
        r['realign_delta_cd_l2_mean'] = g['realign_abs_delta_cd_l2'].mean()
        r['realign_delta_cd_l2_max'] = g['realign_abs_delta_cd_l2'].max()
        fc = pd.DataFrame(info['frame_consistency'])
        r['frame_rot_median'], r['frame_rot_max'] = fc['rot_to_ref_deg'].median(), fc['rot_to_ref_deg'].max()
        r['frame_tilt_median'], r['frame_tilt_max'] = fc['tilt_to_ref_deg'].median(), fc['tilt_to_ref_deg'].max()
        r['frame_raw_over_aligned_cd'] = float((fc['raw_cd_l2'] / fc['aligned_cd_l2']).median())
        r['frame_raw_cd_l2_median'] = fc['raw_cd_l2'].median()
        r['frame_aligned_cd_l2_median'] = fc['aligned_cd_l2'].median()
        r['gen_s_total'] = g['gen_s'].astype(float).sum() + g['glb_s'].astype(float).sum()
        r['eval_s'] = info.get('eval_seconds', np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(x, p=3):
    if isinstance(x, str):
        return x
    if pd.isna(x):
        return '-'
    if abs(x) != 0 and (abs(x) < 1e-2 or abs(x) >= 1e4):
        return f'{x:.2e}'
    return f'{x:.{p}f}'


def md_table(df, cols, headers):
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(fmt(r[c]) for c in cols) + ' |')
    return '\n'.join(lines)


def with_mean_row(t, label='**mean**'):
    m = t.mean(numeric_only=True)
    m['object'], m['category'] = label, ''
    return pd.concat([t, m.to_frame().T], ignore_index=True)


def condition_section(cond, df, t, gen_log):
    L = [f'## Condition `{cond}`', '']
    tm = with_mean_row(t)
    L += ['### 1. Headroom: E[random] vs best-of-K oracle vs worst-of-K',
          'CD values are on the unit-bounding-box scale (L2 = squared distances; L1 = mean distances). '
          'Oracle gap = E[random] - best. Ratio = gap / alignment noise floor.', '',
          '**Chamfer (L2, 10k pts)**', '',
          md_table(tm, ['object', 'category', 'cd_l2_mean', 'cd_l2_best', 'cd_l2_worst', 'cd_l2_gap', 'floor_cd_l2',
                        'ratio_gap_cd_l2'],
                   ['object', 'category', 'E[random]', 'best', 'worst', 'oracle gap', 'noise floor', 'gap/floor']),
          '', '**Chamfer (L1, mean NN distance)** - less outlier-dominated than L2, but weighs small uniform errors (surface sampling, the floor\'s vertex jitter) '
          'more heavily, so L1 and L2 ratios can disagree in either direction', '',
          md_table(tm, ['object', 'cd_l1_mean', 'cd_l1_best', 'cd_l1_worst', 'cd_l1_gap', 'floor_cd_l1', 'ratio_gap_cd_l1'],
                   ['object', 'E[random]', 'best', 'worst', 'oracle gap', 'noise floor', 'gap/floor']),
          '', '**F-score @ 0.05** (higher is better; floor = 1 - F of re-aligned GT)', '',
          md_table(tm, ['object', 'fscore_mean', 'fscore_best', 'fscore_worst', 'fscore_gap', 'floor_fscore_loss'],
                   ['object', 'E[random]', 'best', 'worst', 'oracle gap', 'floor (1-F)']),
          '', '**Held-out LPIPS (8 views, AlexNet)** (lower is better; floor = LPIPS of re-aligned jittered GT)', '',
          md_table(tm, ['object', 'heldout_lpips_mean', 'heldout_lpips_best', 'heldout_lpips_worst',
                        'heldout_lpips_gap', 'floor_lpips', 'ratio_gap_lpips'],
                   ['object', 'E[random]', 'best', 'worst', 'oracle gap', 'noise floor', 'gap/floor']),
          '', '**Held-out silhouette IoU**', '',
          md_table(tm, ['object', 'heldout_iou_mean', 'heldout_iou_best', 'heldout_iou_worst', 'heldout_iou_gap'],
                   ['object', 'E[random]', 'best', 'worst', 'oracle gap']), '']
    L += ['### 2. Diversity and alignment precision', '',
          md_table(tm, ['object', 'pairwise_cd_l2_mean', 'floor_cd_l2', 'floor_cd_l2_max', 'sampling_floor_cd_l2',
                        'ratio_pairwise_cd_l2', 'ratio_pairwise_cd_l1', 'realign_delta_cd_l2_mean',
                        'realign_delta_cd_l2_max', 'floor_rot_err_deg_median'],
                   ['object', 'mean pairwise CD-L2', 'floor CD-L2 (mean)', 'floor (max)', 'sampling-only floor',
                    'pairwise/floor (L2)', 'pairwise/floor (L1)', 're-align |dCD| mean', 're-align |dCD| max',
                    'floor rot. err (deg, median)']),
          '', '*sampling-only floor*: CD between two independent 10k-point samplings of the same GT surface (no '
          'alignment). *re-align |dCD|*: change in a sample\'s CD-to-GT when its alignment is redone from a random '
          'initial rotation (alignment repeatability on real samples). Floor rotation errors are large for '
          'rotationally symmetric objects by construction (any rotation about the symmetry axis is equally good).', '']
    if t.floor_up_cd_l2.notna().any():
        L += ['**Supplementary upright floor** (04b_upright_floor.py: rotation about the vertical axis + tilt <= 15 deg '
              'instead of arbitrary SO(3); same scale, jitter, alignment and metrics). *flipped*: spec\'d-floor trials '
              'whose CD exceeds 3x the sampling-only floor, i.e. the alignment landed in a wrong (typically ~180 deg) '
              'basin from an arbitrary starting orientation.', '',
              md_table(tm, ['object', 'floor_cd_l2', 'floor_n_flipped', 'floor_up_cd_l2', 'floor_up_cd_l2_max',
                            'floor_up_rot_err_max', 'ratio_gap_cd_l2', 'ratio_gap_cd_l2_up', 'ratio_gap_cd_l1_up',
                            'ratio_gap_lpips_up', 'ratio_pairwise_cd_l2_up'],
                       ['object', 'spec floor CD-L2', 'flipped trials (of 5)', 'upright floor CD-L2', 'upright (max)',
                        'upright rot. err max (deg)', 'gap/floor L2 (spec)', 'gap/floor L2 (upright)',
                        'gap/floor L1 (upright)', 'gap/floor LPIPS (upright)', 'pairwise/floor L2 (upright)']), '']
    L += ['### 3. Input-view fidelity across seeds', '',
          md_table(tm, ['object', 'input_iou_mean', 'input_iou_std'], ['object', 'input-view IoU mean', 'std across seeds']),
          '']
    L += ['### 4. Frame consistency of raw TRELLIS outputs (each seed aligned to seed 0, before any GT alignment)', '',
          md_table(tm, ['object', 'category', 'frame_rot_median', 'frame_rot_max', 'frame_tilt_median', 'frame_tilt_max',
                        'frame_raw_cd_l2_median', 'frame_aligned_cd_l2_median', 'frame_raw_over_aligned_cd'],
                   ['object', 'category', 'rotation median (deg)', 'rotation max (deg)', 'tilt median (deg)',
                    'tilt max (deg)', 'CD raw frames', 'CD after registration', 'raw/registered']),
          '', '*rotation*: angle of the rotation recovered when registering seed k to seed 0 (unit-box normalized). '
          '*tilt*: change of the up axis only (well-defined even for objects symmetric about the vertical axis). '
          '*raw/registered*: CD between seed k and seed 0 in their raw frames vs after registration; ~1 means '
          'fixed-camera rendering without registration is safe.', '']
    if gen_log is not None and len(gen_log):
        ok = gen_log[gen_log.status == 'ok']
        per = ok.gen_s.astype(float) + ok.glb_s.astype(float)
        L += ['### 5. Compute', '',
              f'- Samples: {len(ok)} ok, {int((gen_log.status != "ok").sum())} failed.',
              f'- Per sample: generation {ok.gen_s.astype(float).median():.1f}s median '
              f'(mean {ok.gen_s.astype(float).mean():.1f}s, includes first-call warm-up), GLB export '
              f'{ok.glb_s.astype(float).median():.1f}s median (mean {ok.glb_s.astype(float).mean():.1f}s).',
              f'- Peak GPU memory (PyTorch allocated): {ok.peak_alloc_glb_gb.astype(float).max():.1f} GB; '
              f'peak reserved {ok.peak_reserved_gb.astype(float).max():.1f} GB.',
              f'- Total GPU time (generation + GLB): {per.sum() / 3600:.2f} h for {len(ok)} samples.',
              f'- Evaluation time: {t.eval_s.sum() / 60:.1f} min for {len(t)} objects '
              f'({t.eval_s.mean():.0f}s/object incl. 120 pairwise alignments at K=16).',
              f'- **Projection, 100 objects x K=16** (median per-sample time): generation+GLB '
              f'{per.median() * 1600 / 3600:.1f} h, evaluation {t.eval_s.mean() * 100 / 3600:.1f} h '
              f'-> ~{(per.median() * 1600 + t.eval_s.mean() * 100) / 3600:.1f} h on {gpu_name()}.', '']
    return L


def verdict(t, suffix=''):
    n = len(t)
    r2, r1 = t['ratio_gap_cd_l2' + suffix], t['ratio_gap_cd_l1' + suffix]
    proceed = int((r2 > RATIO_PROCEED).sum())
    proceed_l1 = int((r1 > RATIO_PROCEED).sum())
    comparable = int(((r2 <= RATIO_PROCEED) & (r2 >= 1 / RATIO_PROCEED)).sum())
    if proceed > n / 2:
        v = 'PROCEED - headroom is real'
    elif comparable > n / 2:
        v = 'CAUTION - oracle gaps are comparable to the alignment noise floor'
    elif n - proceed - comparable > n / 2:
        v = 'LOW DIVERSITY - gaps are small everywhere'
    else:
        v = (f'MIXED - no majority: {proceed} objects above {RATIO_PROCEED:.0f}x the floor, {comparable} comparable, '
             f'{n - proceed - comparable} below 1/{RATIO_PROCEED:.0f}x')
    return v, proceed, proceed_l1, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='*', default=None)
    args = ap.parse_args()
    conds = args.conditions or sorted(os.path.basename(d) for d in glob.glob(os.path.join(EVAL_DIR, '*'))
                                      if os.path.exists(os.path.join(d, 'results.csv')))
    conds = sorted(conds, key=lambda c: c != 'default')
    sections, tables, all_df = [], {}, []
    for cond in conds:
        df = pd.read_csv(os.path.join(EVAL_DIR, cond, 'results.csv'))
        infos = {os.path.splitext(os.path.basename(p))[0]: json.load(open(p))
                 for p in glob.glob(os.path.join(EVAL_DIR, cond, 'objects', '*.json'))}
        df = df[df.object.isin(infos)]
        t = per_object_table(df, infos)
        t.to_csv(os.path.join(EVAL_DIR, cond, 'per_object_summary.csv'), index=False)
        log_path = os.path.join(OUT, 'samples', cond, 'gen_log.csv')
        gen_log = pd.read_csv(log_path) if os.path.exists(log_path) else None
        sections += condition_section(cond, df, t, gen_log)
        tables[cond] = t
        all_df.append(df)
    pd.concat(all_df).to_csv(os.path.join(OUT, 'results.csv'), index=False)

    t = tables[conds[0]]
    v, n_proc, n_proc_l1, n = verdict(t)
    ts = t.sort_values('ratio_gap_cd_l2', ascending=False)
    head = ['# TRELLIS best-of-K feasibility pilot - summary', '',
            f'Condition used for the verdict: `{conds[0]}`. Objects: {n}. K = {int(t.K.max())}.', '',
            '## Verdict', '',
            f'**{v}.** Oracle gap (CD-L2) exceeds {RATIO_PROCEED:.0f}x the alignment noise floor on '
            f'{n_proc}/{n} objects ({n_proc_l1}/{n} using CD-L1; L2 squares distances, so it favours large '
            f'localized errors, while L1 is more sensitive to small uniform ones). Median gap/floor ratio: {t.ratio_gap_cd_l2.median():.1f}x (L2), '
            f'{t.ratio_gap_cd_l1.median():.1f}x (L1).', '',
            '| object | category | gap/floor CD-L2 | gap/floor CD-L1 | gap/floor LPIPS | pairwise/floor CD-L2 |',
            '|---|---|---|---|---|---|']
    for _, r in ts.iterrows():
        head.append(f"| {r.object} | {r.category} | {r.ratio_gap_cd_l2:.1f} | {r.ratio_gap_cd_l1:.1f} | "
                    f"{r.ratio_gap_lpips:.1f} | {r.ratio_pairwise_cd_l2:.1f} |")
    if t.floor_up_cd_l2.notna().all():
        vu, nu, nu1, _ = verdict(t, '_up')
        head += ['', f'**With the supplementary upright floor** (see section 2): {vu}. Gap/floor (CD-L2) > '
                 f'{RATIO_PROCEED:.0f} on {nu}/{n} objects ({nu1}/{n} with CD-L1); median '
                 f'{t.ratio_gap_cd_l2_up.median():.1f}x (L2), {t.ratio_gap_cd_l1_up.median():.1f}x (L1).', '',
                 '| object | category | gap/floor CD-L2 (upright) | gap/floor CD-L1 (upright) | gap/floor LPIPS (upright) | '
                 'pairwise/floor CD-L2 (upright) |', '|---|---|---|---|---|---|']
        for _, r in t.sort_values('ratio_gap_cd_l2_up', ascending=False).iterrows():
            head.append(f"| {r.object} | {r.category} | {r.ratio_gap_cd_l2_up:.1f} | {r.ratio_gap_cd_l1_up:.1f} | "
                        f"{r.ratio_gap_lpips_up:.1f} | {r.ratio_pairwise_cd_l2_up:.1f} |")
    cat = t.groupby('category')[['ratio_gap_cd_l2', 'ratio_gap_cd_l1', 'ratio_pairwise_cd_l2']].median()
    head += ['', 'Median ratios by category:', '', md_table(cat.reset_index(), ['category', 'ratio_gap_cd_l2',
             'ratio_gap_cd_l1', 'ratio_pairwise_cd_l2'], ['category', 'gap/floor L2', 'gap/floor L1', 'pairwise/floor L2']),
             '', f'Largest gap: **{ts.object.iloc[0]}** ({ts.category.iloc[0]}); smallest gap: '
             f'**{ts.object.iloc[-1]}** ({ts.category.iloc[-1]}).', '']
    if len(conds) > 1:
        head += ['## Default vs reduced CFG', '',
                 '| condition | E[CD-L2] | best CD-L2 | gap CD-L2 | mean pairwise CD-L2 | gap/floor (median) | E[LPIPS] | best LPIPS |',
                 '|---|---|---|---|---|---|---|---|']
        for c in conds:
            tc = tables[c]
            head.append(f'| {c} | {fmt(tc.cd_l2_mean.mean())} | {fmt(tc.cd_l2_best.mean())} | {fmt(tc.cd_l2_gap.mean())} | '
                        f'{fmt(tc.pairwise_cd_l2_mean.mean())} | {tc.ratio_gap_cd_l2.median():.1f} | '
                        f'{fmt(tc.heldout_lpips_mean.mean())} | {fmt(tc.heldout_lpips_best.mean())} |')
        head.append('')
    open(os.path.join(OUT, 'summary_tables.md'), 'w', encoding='utf-8').write('\n'.join(head + sections))
    print('\n'.join(head))


if __name__ == '__main__':
    main()
