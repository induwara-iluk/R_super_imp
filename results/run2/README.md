# Run 2 (Kaggle, 2× T4): full time budget, prediction inside the pancreas ROI

This run used the notebook from PR #4. All stages finished in 10.15 h.
It was downloaded the same way as run 1: logs, histories, metrics, analysis CSVs and figures. Predictions and checkpoints are not in git.

To redraw the figures from the cached scores, run `python analysis/analyze_run.py results/run2`.
Figures 09 and 10 need the dataset, so they are the ones drawn on Kaggle.

## Settings
- **Baseline:** 72 epochs × 200 iterations, lr 1e-3.
- **Fine-tunes:** 36 epochs each, lr 1e-4, starting from the baseline.
- **Warm-up:** 5 % of each run.
- **Time per run:** baseline 2.0 h, control 1.0 h, volume 1.7 h, volume_ball 4.3 h. Ball Loss is about 2.5× slower than Volume Loss.
- **Prediction:** only inside the ground-truth pancreas bounding box + 48 mm (`roi_margin 48`), with zeros elsewhere.

## Results (50 test CTs, pancreas ROI)
| model | lesion Dice | pancreas Dice | lesion recall | precision | F1 | FP blobs / CT |
|---|---|---|---|---|---|---|
| baseline | 0.204 | 0.753 | 30/51 | 0.200 | 0.299 | 2.40 |
| control | 0.197 | 0.761 | 28/51 | 0.214 | 0.308 | 2.06 |
| volume | 0.221 | 0.759 | 36/51 | 0.193 | 0.303 | 3.02 |
| volume_ball | 0.225 | 0.757 | 36/51 | 0.180 | 0.287 | 3.28 |

Comparison with `control`, paired over the same 50 CTs (`figures/07`):
- **volume_ball:** lesion Dice +0.029 (95 % CI +0.008 to +0.050). Better in 27 CTs, worse in 9; Wilcoxon p = 0.003.
- **volume:** +0.024 (CI +0.006 to +0.043), p = 0.01.
- **Pancreas Dice:** no change.
- **Detection by size** (`figures/08`):
  - small tumours: 6/17 with a report loss vs 3/17 for control;
  - medium: 14/17 vs 10/17;
  - large: 16/17 vs 15/17.
- **Cost:** about one extra false-positive blob per CT.

## Notes
- **Why the whole-CT and ROI rows matched.** Because prediction runs only inside the ROI, the notebook's "whole_ct" rows were exact copies of the "pancreas_roi" rows (the Kaggle log shows both).
  - `analyze_run.py` now reads `roi_margin` from `logs/predict_*.json`. When it is set, the script scores and plots only the ROI.
  - Figure 06 (where the predictions are) is dropped in that case, because nothing is predicted outside the ROI.
- **The ROI is optimistic.** It comes from the ground-truth pancreas. A real pipeline would first need an organ model.
- **Crop statistics now work.** In the last epoch of each fine-tune: 204 mask crops; report crops 167 on a segment, 11 where the crop failed, 18 random.
