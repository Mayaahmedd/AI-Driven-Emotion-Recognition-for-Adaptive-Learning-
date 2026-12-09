# Ablation Study: ResNet50 + SE + BiLSTM + Temporal Attention

This folder contains a configurable ablation study for the facial emotion recognition model.

## Architecture

Full model (A4): ResNet50 -> SE Block -> 2-layer BiLSTM -> Temporal Attention -> Multi-label Classifier

## Ablation Variants

| Variant | SE Block | Temporal Attention | BiLSTM Layers | Frames | Description |
|---------|----------|--------------------|---------------|--------|-------------|
| A1      | No       | No                 | 2             | 24     | Baseline: ResNet50 + BiLSTM only |
| A2      | Yes      | No                 | 2             | 24     | Add SE block |
| A3      | No       | Yes                | 2             | 24     | Add Temporal Attention |
| A4      | Yes      | Yes                | 2             | 24     | Full model (reference) |
| A5      | Yes      | Yes                | 1             | 24     | Reduced BiLSTM depth |
| A6      | Yes      | Yes                | 2             | 16     | Reduced sequence length |

## File Structure

```
ablation_study/
├── config.py              # Configuration flags (modify this to select variant)
├── model.py               # Unified model with configurable SE/Attention/LSTM
├── dataset.py             # DAiSEE dataset loader (same as exp38)
├── train.py               # Training script (reads config.py)
├── evaluate.py            # Test evaluation script
├── make_balanced_csv.py   # Oversampling for class balance
├── run_ablation.py        # Automated runner for all variants
├── requirements.txt
└── README.md
```

## Usage

### Option 1: Run a single variant

Edit `config.py` to set the desired flags, then:

```bash
python make_balanced_csv.py   # Only needed once
python train.py
python evaluate.py
```

### Option 2: Run all variants automatically

```bash
python run_ablation.py              # Train + evaluate all 6 variants
python run_ablation.py A1 A3        # Train + evaluate specific variants
python run_ablation.py --eval-only  # Evaluate only (models must exist)
```

### Option 3: Run on Kaggle notebook

```python
# Cell 1: Upload this folder to /kaggle/working/ablation_study/
import sys
sys.path.insert(0, "/kaggle/working/ablation_study")

# Cell 2: Create balanced CSV (run once)
from make_balanced_csv import main as make_csv
make_csv()

# Cell 3: Train a single variant
import config
config.USE_SE = False
config.USE_TEMPORAL_ATTENTION = False
config.BILSTM_LAYERS = 2
config.SEQUENCE_LENGTH = 24
from train import main as train_main
train_main()

# Cell 4: Evaluate
from evaluate import main as eval_main
eval_main()
```

## Configuration Flags

In `config.py`:

```python
USE_SE = True/False                  # Include SE block
USE_TEMPORAL_ATTENTION = True/False  # Include Temporal Attention (False = mean pooling)
BILSTM_LAYERS = 1 or 2              # Number of BiLSTM layers
SEQUENCE_LENGTH = 16 or 24           # Frames per video clip
```

## Output

Each variant saves to `checkpoints/<variant_name>/`:
- `best_model.pt` - Best checkpoint (with config metadata)
- `train_log.json` - Per-epoch training metrics
- `best_val_report.json` - Best validation metrics
- `test_report.json` - Test set evaluation
- `test_report.txt` - Human-readable test report
- `test_predictions.csv` - Per-sample predictions

The automated runner also produces `ablation_summary.json` with a comparison table.

## Key Design Decisions

- **Minimal changes**: The model, dataset, training loop, loss function, optimizer, scheduler, threshold tuning, and metrics are identical to the original exp38 code.
- **Configuration only**: Variants differ only by the 4 flags above. No code branches needed.
- **When SE is disabled**: The SE block is simply skipped; features pass directly from ResNet50 to BiLSTM.
- **When Temporal Attention is disabled**: Mean pooling over the temporal dimension replaces the attention-weighted sum.
- **A4 is the reference**: Its results match the existing exp38 trained model; no retraining needed if you already have those results.
