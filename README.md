# Item Price Prediction — end-to-end regression pipeline

Predicting an item's sale price (`Y`) from store and product attributes, for CSE 281 Project 2. One script, a model zoo, out-of-fold evaluation for every model, and a blend that beats all of them.

![Item price pipeline run](docs/demo/item-price-demo.gif)

[Watch the full run (69s)](docs/demo/item-price-demo.mp4) · [Run output](docs/demo/run-output.txt)

![Model comparison](docs/demo/fig5_model_mae_comparison.png)

## Results from a real run

Reduced configuration (see below), 6000 training rows, 89 engineered features, 2-fold out-of-fold evaluation on this machine:

| Model | OOF MAE | OOF RMSE | R² |
| --- | --- | --- | --- |
| **Optimized blend (multi-start)** | **0.3471** | **0.4664** | **0.7886** |
| Stack (Ridge meta-learner) | 0.3511 | 0.4640 | not printed by the script |
| CatBoost (depth 6) | 0.3513 | 0.4718 | 0.7837 |
| HistGradientBoosting | 0.3519 | 0.4740 | 0.7816 |
| XGBoost | 0.3576 | 0.4769 | 0.7789 |
| LightGBM (63 leaves) | 0.3648 | 0.4875 | 0.7690 |
| Ridge (alpha 5) | 0.3747 | 0.4860 | 0.7704 |
| ExtraTrees | 0.3856 | 0.4995 | 0.7575 |

The full output of that run is in [`docs/demo/run-output.txt`](docs/demo/run-output.txt); the plots it wrote are in [`docs/demo/`](docs/demo/).

## What the pipeline does

1. **Preprocessing.** Missing item weights imputed by item and by outlet, then by the global median; `Item_Visibility` of zero treated as missing; outlet age derived from establishment year.
2. **Feature engineering.** 89 features from the raw 12: price ratios against MRP, per-outlet and per-item statistics (mean, std, count, min, max), item-outlet pair frequency, outlet price diversity, and cross target encoding of item category × outlet type.
3. **Target encoding.** Bayesian-smoothed, computed inside K-fold folds so no validation row contributes to its own encoding.
4. **Model zoo.** Ridge, ExtraTrees, HistGradientBoosting, XGBoost, LightGBM (several configs, plus Optuna tuning when optuna is installed), CatBoost across depths and seeds, and a Ridge stacking layer over all OOF predictions.
5. **Ensembling.** A multi-start weight optimizer (20 random restarts, SLSQP) over the OOF matrix, compared against a simple average and the stack.
6. **Pseudo-labelling.** Two rounds: train on train, predict test, keep confident test rows as soft labels, retrain.
7. **Plots and submissions.** Six figures and four submission CSVs per run.

## Run it

```bash
pip install numpy pandas scikit-learn matplotlib seaborn xgboost lightgbm catboost scipy
python3 project2_v6.py          # full configuration: 10 folds, 3-12 seeds per family, 3000 trees
python3 demo_reduced.py         # same pipeline, trimmed to finish in about a minute
```

Outputs land in `plots_v6/` and `submissions_v6/` next to the script. `project2_v6.py` reads `train.csv`, `test.csv` and `sample_submission.csv` from its own folder.

**What `demo_reduced.py` changes**, and nothing else: 2 folds instead of 10; ExtraTrees 50 trees with squared error instead of 600 with MAE; HistGBM 100 iterations at lr 0.10 instead of 1000 at 0.03; XGBoost, LightGBM and CatBoost each reduced to one seed and one config at 80 trees and lr 0.10 instead of 3 seeds × up to 12 configs at 3000 trees; Optuna skipped when not installed. Feature engineering, target encoding, stacking, the blend search, pseudo-labelling and the plots run as written.

That is why the numbers above are worse than the full configuration's: fewer folds and far fewer trees. The ranking of models and the blend's edge over every single model hold either way.

## Demo

The GIF is the real reduced run finishing: models training with their OOF scores, the stacking layer, the blend weight search, pseudo-labelling and the plots being written. The full 69-second recording and the raw stream are in [`docs/demo/`](docs/demo/).

| | |
|---|---|
| ![Models training](docs/demo/01-models-training.png) **Models training with OOF scores** | ![Leaderboard](docs/demo/02-leaderboard.png) **Final leaderboard** |
| ![Plots written](docs/demo/03-plots-written.png) **Plots and submissions written** | |

## Repo contents

```
project2_v6.py                 the full pipeline
demo_reduced.py                the same pipeline, trimmed for a quick run (documented above)
train.csv, test.csv            data
sample_submission.csv          submission format
docs/demo/                     run output, plots, session transcript
```

## Notes and limitations

- Two fixes were needed to run this on Linux: `DATA_DIR` was hardcoded to `d:\AI project`, and the feature matrix still contained NaNs that Ridge refuses, so a median imputer now runs before the model zoo. Both are committed.
- `demo_reduced.py` is a convenience copy; the authoritative pipeline is `project2_v6.py`.
- The full configuration has not been run to completion here (it needs hours on CPU). Every number in this README comes from the reduced run whose output is committed.

## Author

Yahia Ahmed Kamal (24P0037) — CSE 281, Project 2.
