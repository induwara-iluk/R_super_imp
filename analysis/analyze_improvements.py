"""Analysis of the improvement notebook (R_super_2.ipynb): tumour CTs (MSD test) + healthy CTs (NIH test).

usage: python analysis/analyze_improvements.py <work dir> --msd-data <rsuper_data> --healthy-data <healthy_data>
                                               [--pairs '[["volume_H","control_H"], ...]'] [--workers 4]

Expects <work>/results/test/<model>/<id>.npz and <work>/results/healthy_test/<model>/<id>.npz with keys
'pred' (thresholded at 0.5, 5 channels) and 'prob_lesion' (uint8, probability x 255), predicted inside the
ground-truth pancreas bbox + 48 mm.  Writes <work>/analysis2/*.csv and <work>/figures2/*.png.

Metrics (lesion components >= 50 mm^3, 26-connectivity, as in analyze_run.py):
  tumour CTs : lesion Dice, pancreas Dice, lesion recall (GT tumour touched by a prediction), false-positive
               blobs per CT (predicted components touching no GT tumour), predicted tumour volume
  healthy CTs: false-positive blobs per CT, specificity (share of healthy CTs with no predicted blob),
               predicted tumour volume
  threshold sweep 0.1-0.9 on the lesion probability -> FROC (recall vs FP blobs per CT) and specificity
  patient level: does this CT have a tumour?  score = largest predicted tumour component (mm^3) at 0.5;
               ROC AUC over tumour CTs vs healthy CTs, sensitivity and specificity at 'any blob'
  paired differences (lesion Dice on the tumour CTs): bootstrap 95 % CI and Wilcoxon signed-rank p
"""
import os, sys, json, glob, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats

CLASSES = ['pancreas', 'pancreas_body', 'pancreas_head', 'pancreas_tail', 'pancreatic_lesion']
LES, PANC = CLASSES.index('pancreatic_lesion'), CLASSES.index('pancreas')
MIN_VOX = 50
THRESHOLDS = [round(t, 1) for t in np.arange(0.1, 0.95, 0.1)]
STRUCT = np.ones((3, 3, 3), bool)
ORDER = ['baseline', 'control', 'volume', 'volume_ball', 'control_H', 'volume_H', 'localvol', 'localvol_H']
COL = {'baseline': '#7a7974', 'control': '#2a78d6', 'volume': '#eb6834', 'volume_ball': '#1baf7a',
       'control_H': '#89b4ea', 'volume_H': '#f3a47f', 'localvol': '#8a5cd6', 'localvol_H': '#c2a5ee'}


def comps(mask):
    cc, n = ndi.label(mask, structure=STRUCT)
    if not n:
        return cc, [], []
    sz = ndi.sum(mask, cc, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sz) if s >= MIN_VOX]
    return cc, keep, [int(sz[i - 1]) for i in keep]


def score_case(args):
    work, split, data, model, bd = args
    gt = np.load(f'{data}/eval_npz/{bd}_gt.npz')['arr_0']
    z = np.load(f'{work}/results/{split}/{model}/{bd}.npz')
    pred, prob = z['pred'], z['prob_lesion'] if 'prob_lesion' in z.files else None
    les_gt, panc_gt = gt[LES] > 0, gt[PANC] > 0
    # restrict the work to the region where anything is predicted or annotated (predictions are ROI-only)
    nz = (pred[LES] > 0) | les_gt | (prob > 25 if prob is not None else False)
    if nz.any():
        idx = np.argwhere(nz); lo, hi = idx.min(0), idx.max(0) + 1
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    else:
        sl = tuple(slice(0, 1) for _ in range(3))
    les_gt_c = les_gt[sl]
    ccg, gid, gsz = comps(les_gt_c)
    rows = []
    thr_list = THRESHOLDS if prob is not None else [0.5]
    for t in thr_list:
        lp = (prob[sl] >= round(t * 255)) if prob is not None else (pred[LES][sl] > 0)
        if prob is not None and t == 0.5:
            lp = pred[LES][sl] > 0                         # the saved 0.5 mask (identical up to rounding)
        ccp, pid, psz = comps(lp)
        det = [bool(lp[ccg == i].any()) for i in gid]
        fp = sum(not les_gt_c[ccp == j].any() for j in pid)
        rows.append(dict(model=model, case=bd, split=split, thr=t, gt_lesions=len(gid), tp=sum(det), fp=fp,
                         largest_blob=max(psz) if psz else 0, pred_vol=int(lp.sum()), gt_vol=int(les_gt_c.sum())))
    lp = pred[LES] > 0
    s = lp.sum() + les_gt.sum()
    panc_p = pred[PANC] > 0
    case = dict(model=model, case=bd, split=split,
                dice_lesion=2 * (lp & les_gt).sum() / s if s else np.nan,
                dice_pancreas=2 * (panc_p & panc_gt).sum() / max(1, panc_p.sum() + panc_gt.sum()),
                max_prob=float(prob.max()) / 255 if prob is not None else np.nan)
    lp5 = pred[LES][sl] > 0
    lesions = [dict(model=model, case=bd, lesion_vox=v, detected=bool(lp5[ccg == i].any())) for i, v in zip(gid, gsz)]
    return rows, case, lesions


def auc(pos, neg):
    """ROC AUC = P(score_tumour > score_healthy) + 0.5 P(tie) (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def roc_points(pos, neg):
    th = np.unique(np.concatenate([pos, neg, [np.inf]]))[::-1]
    return [(float((neg >= t).mean()), float((pos >= t).mean())) for t in th] + [(1.0, 1.0)]


def paired(case_df, a, b, n_boot=5000, seed=0):
    d = case_df[case_df.split == 'test'].pivot(index='case', columns='model', values='dice_lesion')
    if a not in d or b not in d:
        return None
    diff = (d[a] - d[b]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, (n_boot, len(diff))).mean(1)
    try:
        p = stats.wilcoxon(diff[diff != 0]).pvalue if (diff != 0).sum() > 0 else 1.0
    except ValueError:
        p = 1.0
    return dict(model=a, reference=b, mean_diff=diff.mean(), ci_low=np.percentile(boots, 2.5),
                ci_high=np.percentile(boots, 97.5), wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                wilcoxon_p=p, n=len(diff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('--msd-data', required=True); ap.add_argument('--healthy-data', required=True)
    ap.add_argument('--pairs', default='[]'); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    work = a.work.rstrip('/\\')
    out_a, out_f = f'{work}/analysis2', f'{work}/figures2'
    os.makedirs(out_a, exist_ok=True); os.makedirs(out_f, exist_ok=True)
    models = [m for m in ORDER if os.path.isdir(f'{work}/results/test/{m}')]
    models += sorted(set(os.listdir(f'{work}/results/test')) - set(models)) if os.path.isdir(f'{work}/results/test') else []
    jobs = []
    for split, data in [('test', a.msd_data), ('healthy_test', a.healthy_data)]:
        ids = pd.read_csv(f'{data}/meta/ids_{split}.csv')['BDMAP ID'].tolist()
        for m in models:
            jobs += [(work, split, data, m, b) for b in ids if os.path.exists(f'{work}/results/{split}/{m}/{b}.npz')]
    rows, cases, lesions = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (r, c, l) in enumerate(ex.map(score_case, jobs, chunksize=4)):
            rows += r; cases.append(c); lesions += l
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                print(f'scored {k + 1}/{len(jobs)}', flush=True)
    th = pd.DataFrame(rows); cs = pd.DataFrame(cases); les = pd.DataFrame(lesions)
    th.to_csv(f'{out_a}/per_case_threshold.csv', index=False); cs.to_csv(f'{out_a}/per_case.csv', index=False)
    les.to_csv(f'{out_a}/per_lesion.csv', index=False)

    # ---- summary at 0.5
    t5 = th[th.thr == 0.5]
    summ = []
    for m in models:
        tu, he = t5[(t5.model == m) & (t5.split == 'test')], t5[(t5.model == m) & (t5.split == 'healthy_test')]
        ct, ch = cs[(cs.model == m) & (cs.split == 'test')], cs[(cs.model == m) & (cs.split == 'healthy_test')]
        pos, neg = tu.largest_blob.to_numpy(), he.largest_blob.to_numpy()
        summ.append(dict(model=m, n_tumour_ct=len(tu), n_healthy_ct=len(he),
                         lesion_dice=ct.dice_lesion.mean(), pancreas_dice=ct.dice_pancreas.mean(),
                         healthy_pancreas_dice=ch.dice_pancreas.mean() if len(ch) else np.nan,
                         lesion_recall=tu.tp.sum() / max(1, tu.gt_lesions.sum()), tp=int(tu.tp.sum()), n_lesions=int(tu.gt_lesions.sum()),
                         fp_per_tumour_ct=tu.fp.mean(), fp_per_healthy_ct=he.fp.mean() if len(he) else np.nan,
                         specificity=(he.fp == 0).mean() if len(he) else np.nan,
                         patient_sensitivity=(tu.largest_blob > 0).mean(),
                         auc_largest_blob=auc(pos, neg), auc_max_prob=auc(ct.max_prob, ch.max_prob) if len(ch) else np.nan,
                         pred_vol_median_tumour=tu.pred_vol.median(), gt_vol_median=tu.gt_vol.median(),
                         pred_vol_median_healthy=he.pred_vol.median() if len(he) else np.nan))
    summ = pd.DataFrame(summ)
    summ.to_csv(f'{out_a}/summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.round(3).to_string(index=False))

    sweep = th.groupby(['model', 'split', 'thr']).agg(tp=('tp', 'sum'), n=('gt_lesions', 'sum'), fp_per_ct=('fp', 'mean'),
                                                       spec=('fp', lambda v: float((v == 0).mean()))).reset_index()
    sweep['recall'] = sweep.tp / sweep.n.clip(lower=1)
    sweep.to_csv(f'{out_a}/threshold_sweep.csv', index=False)

    pairs = [p for p in json.loads(a.pairs) if p[0] in models and p[1] in models]
    pr = pd.DataFrame([x for x in (paired(cs, p[0], p[1]) for p in pairs) if x])
    pr.to_csv(f'{out_a}/paired_differences.csv', index=False)
    if len(pr):
        print(pr.round(4).to_string(index=False))
    figures(work, out_f, models, summ, sweep, th, pr, cs)


def figures(work, out, models, summ, sweep, th, pr, cs):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.3,
                         'font.size': 9})
    col = [COL.get(m, '#444') for m in models]
    S = summ.set_index('model').loc[models]
    mets = [('lesion_dice', 'lesion Dice (tumour CTs)'), ('lesion_recall', 'lesion recall (tumour CTs)'),
            ('fp_per_tumour_ct', 'false blobs / tumour CT'), ('fp_per_healthy_ct', 'false blobs / healthy CT'),
            ('specificity', 'specificity (healthy CTs)'), ('auc_largest_blob', 'patient AUC')]
    fig, axes = plt.subplots(1, len(mets), figsize=(18, 3.6))
    for ax, (k, t) in zip(axes, mets):
        v = S[k].to_numpy(float)
        ax.bar(range(len(models)), v, 0.75, color=col)
        for i, x in enumerate(v):
            if np.isfinite(x):
                ax.text(i, x, f'{x:.2f}', ha='center', va='bottom', fontsize=7.5)
        ax.set_xticks(range(len(models)), models, rotation=40, ha='right', fontsize=8); ax.set_title(t, fontsize=9.5)
    fig.suptitle('Tumour CTs (MSD test) and healthy CTs (NIH test), threshold 0.5, pancreas ROI', fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{out}/01_metrics.png', dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for m in models:
        d = sweep[(sweep.model == m) & (sweep.split == 'test')].sort_values('thr')
        axes[0].plot(d.fp_per_ct, d.recall, '-o', ms=3, color=COL.get(m), label=m)
        h = sweep[(sweep.model == m) & (sweep.split == 'healthy_test')].sort_values('thr')
        if len(h):
            axes[1].plot(h.thr, h.spec, '-o', ms=3, color=COL.get(m), label=m)
    axes[0].set_xlabel('false-positive blobs per tumour CT'); axes[0].set_ylabel('lesion recall')
    axes[0].set_title('FROC on tumour CTs (threshold 0.1 ... 0.9)'); axes[0].legend(fontsize=8)
    axes[1].set_xlabel('threshold'); axes[1].set_ylabel('specificity: healthy CTs with no blob')
    axes[1].set_title('Healthy CTs: specificity vs threshold')
    fig.tight_layout(); fig.savefig(f'{out}/02_froc_and_specificity.png', dpi=130); plt.close(fig)

    t5 = th[th.thr == 0.5]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m in models:
        pos = t5[(t5.model == m) & (t5.split == 'test')].largest_blob.to_numpy(float)
        neg = t5[(t5.model == m) & (t5.split == 'healthy_test')].largest_blob.to_numpy(float)
        if len(neg):
            pts = np.array(roc_points(pos, neg))
            ax.plot(pts[:, 0], pts[:, 1], '-', color=COL.get(m), label=f'{m} (AUC {auc(pos, neg):.2f})')
    ax.plot([0, 1], [0, 1], ':', color='#999'); ax.set_xlabel('1 - specificity'); ax.set_ylabel('sensitivity')
    ax.set_title('Patient level: tumour vs healthy CT\n(score = largest predicted tumour blob)'); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(f'{out}/03_patient_roc.png', dpi=130); plt.close(fig)

    if len(pr):
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(pr) + 1.2))
        for i, r in pr.reset_index(drop=True).iterrows():
            ax.plot([r.ci_low, r.ci_high], [i, i], color=COL.get(r.model, '#444'), lw=2)
            ax.plot(r.mean_diff, i, 'o', color=COL.get(r.model, '#444'))
            p = 'p < 0.01' if r.wilcoxon_p < 0.01 else f'p = {r.wilcoxon_p:.2f}'
            ax.text(r.ci_high, i, f'  {r.mean_diff:+.3f}  ({r.wins} better / {r.losses} worse, {p})', va='center', fontsize=8)
        ax.axvline(0, color='k', lw=1)
        ax.set_yticks(range(len(pr)), [f'{a} - {b}' for a, b in zip(pr.model, pr.reference)]); ax.invert_yaxis()
        ax.set_xlabel('change in lesion Dice on the 50 tumour CTs (mean, 95 % bootstrap CI)')
        lo, hi = pr.ci_low.min(), pr.ci_high.max(); ax.set_xlim(lo - 0.1 * (hi - lo + 1e-3), hi + 1.2 * (hi - lo + 1e-3))
        fig.tight_layout(); fig.savefig(f'{out}/04_paired_differences.png', dpi=130); plt.close(fig)

    hs = {}
    for m in models:
        p = f'{work}/exp/{m}/history.jsonl'
        if os.path.exists(p):
            hs[m] = pd.DataFrame([json.loads(l) for l in open(p)])
    keys = ['segmentation', 'dice_volume_loss', 'ball_loss_dice', 'local_in', 'local_out']
    keys = [k for k in keys if any(k in h for h in hs.values())]
    if hs and keys:
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.2), squeeze=False)
        for ax, k in zip(axes[0], keys):
            for m, h in hs.items():
                if k in h:
                    ax.plot(h.epoch, h[k], color=COL.get(m), label=m)
            ax.set_title(k); ax.set_xlabel('epoch')
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f'{out}/05_training_losses.png', dpi=130); plt.close(fig)
    print('figures in', out)


if __name__ == '__main__':
    main()
