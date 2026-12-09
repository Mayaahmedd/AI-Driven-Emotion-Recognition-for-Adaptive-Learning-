# FER experiments

This folder holds the code and test reports of the other FER experiments we ran on DAiSEE before and after the reported model.
The reported model is in `../exp38_multilabel_resnet_se_bilstm2_attention_24frames/`, and the engagement check is in `../exp42_engagement_level3/`.

Each folder has its training, evaluation and model code. Most also have a `results/` folder with the test report and test predictions.
Model weights and DAiSEE frames and labels are not included. DAiSEE must be obtained from its authors under its licence.
The experiments ran on Kaggle, so paths inside the scripts point to `/kaggle/...` and need to be changed to run locally.

## Folders used in the paper

| Paper row | Folder | Macro F1 |
|---|---|---|
| Table 5: ResNet50 + BiLSTM + temporal attention | `exp31_resnet_bilstm_attention_balancedcsv` | 0.311 |
| Table 5: ResNet50 + 2-BiLSTM + temporal attention | `exp36_resnet_bilstm2_attention_24frames` | 0.271 |
| Table 5: ShuffleNetV2 + BiLSTM + temporal attention | `exp35_shufflenet_bilstm_attention_oversampled` | 0.266 |
| Table 5: ShuffleNetV2 + SE + 2-BiLSTM + temporal attention | `exp37_shufflenet_se_bilstm2_attention_24frames` | 0.269 |
| Table 5: HOG + LBP + SVM | `baseline_hog_lbp_svm` | 0.214 |
| Table 5: ResNet50 features + SVM | `baseline_resnet50_features_svm` | 0.229 |
| Table 6: EfficientNetV2-S + BiLSTM | `exp10_efficientnetv2s_bilstm` | 0.379 |
| Table 6: EfficientNetV2-S + Transformer | `exp11_efficientnetv2s_transformer` | 0.319 |
| Table 6 and 8: ShuffleNetV2 + SE + 2-BiLSTM, tuned thresholds | `exp16_shufflenetv2_se_bilstm` | 0.445 |
| Table 6: 3D DenseNet + 3D self-attention | `exp19_denseattnet_multilabel` | 0.379 |

## Other experiments

| Folder | What it is |
|---|---|
| `exp04`–`exp09_resnet50_bilstm` | Early ResNet50 + BiLSTM multi-label runs with different losses and sampling |
| `exp12_shufflenet_se_bilstm` | First ShuffleNetV2 + SE + BiLSTM run |
| `exp20_denseattnet_multilabel_soft_weight` | 3D DenseNet with soft class weights |
| `exp22`–`exp28` | Single-label runs (ResNet50, ShuffleNetV2, CBAM + TCN, FaceNet, DenseAttNet, multi-head) |
| `exp29_resnet_bilstm_multihead` | Multi-head ResNet50 + BiLSTM (code only) |
| `exp30_resnet_cbam_3dcnn_agto` | ResNet50 + CBAM + 3D CNN with hyperparameter search |
| `exp34_multilabel_resnet_bilstm_attention_oversampled` | Multi-label ResNet50 + BiLSTM + attention with oversampling |
| `exp39_multilabel_resnet_se_bilstm2_attention_mtcnn` | Reported architecture with MTCNN face crops |
| `exp40_imbalance_ablation` | Oversampling vs loss weighting with the reported architecture |
| `exp41_stability_enhanced` | Reported architecture with EMA and a warm-up scheduler |
| `ablation_study` | Configurable SE / attention / BiLSTM-depth / frame-count ablation |
| `test_dataset.py`, `test_model.py` | Early sanity checks (written for an older folder layout) |
