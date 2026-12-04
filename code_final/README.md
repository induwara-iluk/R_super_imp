# R-Super on MSD Pancreas: final code

Downloaded from Kaggle on 4 Dec 2026. These are the exact files that produced the results. Model checkpoints and CT data are not included.

| Folder | Notebook | Kaggle run | What it does |
|---|---|---|---|
| `1_reproduction/` | `R_super_1.ipynb` | run 2 (10.2 h, 2 × T4) | Reproduction: baseline, control, Volume Loss, Volume + Ball Loss |
| `2_improvements/` | `R_super_2.ipynb` | run 3 (6.4 h, 2 × T4) | Improvements: healthy CTs, new local volume loss, evaluation on healthy CTs |

Each notebook is self-contained. It writes its own `.py` files (`%%writefile` cells), then runs them. The files in each folder are:

| File | Content |
|---|---|
| `rsuper_msd.py` | MSD download, resampling, pancreas thirds, synthetic reports |
| `rsuper_core.py` | Part 1: R-Super losses and augmentations copied line for line (R-Super commit `0cac36f`). Part 2: 3D U-Net, data loader, training, prediction. |
| `rsuper_healthy.py` | (2 only) NIH Pancreas-CT conversion, quality check, "no lesion" reports |
| `analyze_run.py` / `analyze_improvements.py` | Metrics, statistics and figures |
| `R_super_*_run.log` | Full notebook output from Kaggle |
| `logs/`, `exp/*/history.jsonl` | Training and prediction logs, loss per epoch |
| `results/`, `analysis*/`, `figures*/` | Metrics tables and figures |

## Versions
- `2_improvements/` is identical to the git repository (`main`, commit `ee41a35`).
- `1_reproduction/` is the run-2 version. Git has two later changes:
  - `rsuper_core.py` gained the run-3 additions (healthy report sets, local volume loss, saving probabilities). Old configs are not affected.
  - `analyze_run.py` (and the matching notebook cell 13) now scores only the pancreas region when prediction is limited to it.
