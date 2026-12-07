# Exp38: the FER model reported in the paper

ResNet-50 (ImageNet) + Squeeze-and-Excitation + 2-layer BiLSTM (256 per direction) + temporal attention, T = 24 frames, multi-label sigmoid head for Boredom / Engagement / Confusion / Frustration.

- `src_exp38/`: the exact training and evaluation code (written for Kaggle paths; edit `BASE_INPUT` / `CHECKPOINT_DIR` to run elsewhere).
- `results/`: the outputs behind Tables 4 and 5 of the paper.
  - `test_predictions.csv`: per-clip labels, predictions and probabilities on the 1,784 test clips.
  - `test_report.json` / `.txt`: aggregate test metrics.
  - `train_log.json`: per-epoch training loss and validation metrics.
  - `best_val_report.json`: validation metrics at the selected checkpoint.

Run order on Kaggle: `make_balanced_csv_exp38.py` → `train_exp38.py` → `evaluate_exp38.py`.

The trained weights (`best_model.pt`, 117 MB) exceed GitHub's file limit and are distributed with the archived release (see the main README).
