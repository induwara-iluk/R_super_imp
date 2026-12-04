"""
rsuper_healthy.py - NIH Pancreas-CT (healthy pancreas) -> the same training format as rsuper_msd.py,
plus "no lesion" synthetic reports.

Source: NIH Pancreas-CT (Roth et al. 2016, TCIA, DOI 10.7937/K9/TCIA.2016.tNB1kqBU), 82 portal-venous CTs of
people without pancreatic cancer or major abdominal pathology, with a manual pancreas mask.  Used here as the
NIfTI copy on Kaggle (dataset mmxxxx/pancreas-ct-nii: data/PANCREAS_xxxx.nii, label/labelxxxx.nii).

Same steps as rsuper_msd.convert_case (imported from there, nothing re-implemented):
    reorient RAI -> 1 mm (repo resampling) -> body crop -> clip [-991, 500] -> z-score -> head/body/tail thirds
    training cases: crop to pancreas bbox + margin, 4 organ channels (report case, no lesion channel)
    test cases    : body crop, 5 channels with an all-zero lesion channel (the absence of tumour is known)
    (every case is first converted in the test layout; the training copies are cut from it after the split)

Two things specific to this copy (checked on case 0001):
  * the label header differs from the CT header (CT LPI, label LAI, different origin), so the raw arrays are
    NOT index-aligned.  resample_1mm() resamples the label into the CT's physical space, which aligns them.
    A quality check per case (pancreas HU median/IQR, fat in a ring around the mask) catches a misaligned label.
  * a few NIH cases are reported duplicates; identical CTs (hash of a 4 mm thumbnail) are dropped.
"""
import os
import re
import json
import glob
import hashlib

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

import rsuper_msd as M


def find_nih(root='/kaggle/input'):
    """{case number: (ct path, label path)} for every NIH case found under root."""
    cts, labs = {}, {}
    for p in glob.glob(os.path.join(root, '**', '*.nii*'), recursive=True):
        b = os.path.basename(p)
        m = re.match(r'PANCREAS_(\d{4})\.nii(\.gz)?$', b)
        if m:
            cts[int(m.group(1))] = p
        m = re.match(r'label(\d{4})\.nii(\.gz)?$', b)
        if m:
            labs[int(m.group(1))] = p
    return {k: (cts[k], labs[k]) for k in sorted(cts) if k in labs}


def nih_id(n):
    return 'NIHPANC_%04d' % n


def qc_stats(ct_hu, panc):
    """Label/CT agreement on the HU grid: a pancreas is soft tissue (~ 80-130 HU, narrow spread) with fat
    around it.  A flipped or shifted label lands on mixed tissue (wide IQR) and loses the fat ring."""
    v = ct_hu[panc]
    ring = ndi.binary_dilation(panc, iterations=4) & ~panc
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(panc_ml=float(panc.sum()) / 1000, hu_median=float(med), hu_iqr=float(q3 - q1),
                ring_fat=float(np.mean(ct_hu[ring] < -30)) if ring.any() else 0.0,
                n_components=int(ndi.label(panc)[1]))


def qc_ok(q):
    return (20 <= q['panc_ml'] <= 200 and 40 <= q['hu_median'] <= 200 and q['hu_iqr'] <= 80
            and q['ring_fat'] >= 0.05)


def convert_healthy(job):
    """One NIH case -> <out>/eval_npz/NIHPANC_xxxx{.npz,_gt.npz} (body crop, 5 channels, lesion all zero) + record.
    Every case is converted this way first; after the QC/duplicate filter and the split, make_train_copy()
    derives the training version of the healthy_train cases."""
    n, cfg = job['n'], job['cfg']
    bd = nih_id(n)
    dst = os.path.join(cfg['out'], 'eval_npz')
    cache = os.path.join(cfg['out'], 'meta', 'case_cache', bd + '.json')
    if os.path.exists(cache) and os.path.exists(os.path.join(dst, bd + '_gt.npz')):
        with open(cache) as f:
            return json.load(f)

    U, N = M.repo_fns(None)
    img0 = M._read_sitk(job['ct'])
    lab0 = sitk.Cast(M._read_sitk(job['label']) > 0, sitk.sitkUInt8)
    img, lab = M.resample_1mm(img0, lab0, U)
    ct = sitk.GetArrayFromImage(img).astype(np.float32)
    L = sitk.GetArrayFromImage(lab).astype(np.uint8)

    bb = M.body_bbox(ct)
    D = np.asarray(img.GetDirection()).reshape(3, 3)
    origin = (np.asarray(img.GetOrigin()) + D @ np.array([bb[2][0], bb[1][0], bb[0][0]], float)).tolist()
    ct, L = M.crop(ct, bb), M.crop(L, bb)
    panc = L > 0
    q = qc_stats(ct, panc)
    q['ct_hash'] = hashlib.md5(np.round(ct[::4, ::4, ::4] / 10).astype(np.int16).tobytes()).hexdigest()

    ct = np.clip(ct, -991, 500)
    ct = (ct - ct.mean()) / ct.std()
    segs, axis = M.split_pancreas(panc, origin, img.GetDirection())
    channels = {'pancreas': panc, 'pancreas_head': segs['head'], 'pancreas_body': segs['body'],
                'pancreas_tail': segs['tail'], 'pancreatic_lesion': np.zeros_like(panc)}   # known: no tumour
    names = sorted(channels)
    assert names == M.MASK_CLASSES
    lab_arr = np.stack([channels[k] for k in names]).astype(np.int8)
    ct, lab_arr = N.pad(ct, lab_arr)
    os.makedirs(dst, exist_ok=True)
    np.savez_compressed(os.path.join(dst, bd + '.npz'), ct.astype(np.float32))
    np.savez_compressed(os.path.join(dst, bd + '_gt.npz'), lab_arr.astype(np.int8))
    rec = dict(case='PANCREAS_%04d' % n, n=n, bdmap=bd, orig_spacing=list(img0.GetSpacing()),
               orig_size=list(img0.GetSize()), npz_shape=list(ct.shape), pancreas_axis_lps=axis,
               pancreas_vox=int(panc.sum()), qc=q, qc_ok=qc_ok(q))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, 'w') as f:
        json.dump(rec, f)
    return rec


def make_train_copy(out, bd, margin):
    """eval layout -> training layout of rsuper_msd (crop to pancreas bbox + margin, 4 organ channels, no lesion
    channel: a report case).  The CT was z-scored over the body crop before, exactly as for MSD training cases."""
    ct = np.load(os.path.join(out, 'eval_npz', bd + '.npz'))['arr_0']
    lab = np.load(os.path.join(out, 'eval_npz', bd + '_gt.npz'))['arr_0']
    panc = lab[M.MASK_CLASSES.index('pancreas')] > 0
    bb = M.mask_bbox(panc, margin, panc.shape)
    ct, lab = M.crop(ct, bb), M.crop(lab, bb)[:4]
    assert M.MASK_CLASSES[:4] == M.REPORT_CLASSES
    ct, lab = M.pad(ct, lab)
    os.makedirs(os.path.join(out, 'report_npz'), exist_ok=True)
    np.savez_compressed(os.path.join(out, 'report_npz', bd + '.npz'), ct.astype(np.float32))
    np.savez_compressed(os.path.join(out, 'report_npz', bd + '_gt.npz'), lab.astype(np.int8))


def no_lesion_rows(ids):
    """One 'no lesion' report row per CT, in the repo's report format (as rsuper_msd.report_rows writes them)."""
    return [{'Encrypted Accession Number': 'SYN_' + b, 'Tumor ID': 'no lesion', 'Organ': 'no lesion',
             'Tumor Type': 'no lesion', 'Tumor Location': 'no lesion', 'Tumor Size (mm)': 'U',
             'Type Certainty': 'no lesion', 'BDMAP ID': b, 'no lesion': True, 'Standardized Organ': 'u',
             'Standardized Location': '', 'Unknow Tumor Size': 'no'} for b in sorted(ids)]


def split_healthy(numbers, n_train, seed=42):
    """Deterministic split of the usable NIH cases into healthy_train / healthy_test."""
    nums = sorted(numbers)
    perm = np.random.default_rng(seed).permutation(len(nums))
    nums = [nums[i] for i in perm]
    return {'healthy_train': sorted(nums[:n_train]), 'healthy_test': sorted(nums[n_train:])}
