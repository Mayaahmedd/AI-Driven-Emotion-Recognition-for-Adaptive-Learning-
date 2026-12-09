# Exp42: exp38 with engagement = level 3 only

This is exp38 (ResNet-50 + SE + 2-layer BiLSTM + temporal attention, T = 24) with **one change**: how the Engagement label is binarised.

| Label | exp38 | exp42 |
|---|---|---|
| Engagement | levels {2,3} → 1 (95.1 % of test clips positive) | level 3 → 1 (45.6 % positive) |
| Boredom, Confusion, Frustration | levels {2,3} → 1 | unchanged |

Why: under the exp38 rule almost every clip is "engaged", so a model that always answers "engaged" gets the same scores as exp38 did (test TN = 0). With level 3 only, engagement becomes a balanced, learnable task ("very high engagement" vs the rest).

Everything else is identical to exp38: hyperparameters, oversampling, thresholds grid, seed and splits. `evaluate_exp42.py` also reports per-label ROC-AUC.

## Run on Kaggle (GPU T4)

The easiest way is the ready-made notebook in `kaggle_kernel/`. `run_exp42.py` builds the exp42 labels on Kaggle from the official label files in the attached dataset, writes the `src_exp42` scripts and runs all three steps. With the Kaggle CLI (v2+) logged in, run:

```bash
kaggle kernels push -p FER_Module/exp42_engagement_level3/kaggle_kernel --accelerator NvidiaTeslaT4
kaggle kernels output mayaahmedd59/exp42-engagement-level3 -p FER_Module/exp42_engagement_level3/results
```

The notebook is private and uses the private dataset `daisee-frames-private` (frames + official DAiSEE labels).

Manual alternative: upload `labels/` (built by `build_labels_exp42.py`) as a dataset, upload `src_exp42/`, and run `make_balanced_csv_exp42.py`, `train_exp42.py` and `evaluate_exp42.py` in that order.

The results (`test_report.json`, `test_predictions.csv`, `train_log.json`) go into `results/` here. Expect roughly the same runtime as exp38.
