# AI-Driven Emotion Recognition for Adaptive Learning

This is the code for the article *"AI-Driven Emotion Recognition for Adaptive Learning: A Closed-Loop Facial Expression Recognition and Deep Q-Network Tutoring Framework"* (submitted to *Discover Artificial Intelligence*).

The system has two parts:

- **FER module** (`FER_Module/`): multi-label recognition of boredom, engagement, confusion and frustration from 10-s webcam clips (DAiSEE). It uses ResNet-50, a Squeeze-and-Excitation block, a 2-layer BiLSTM and temporal attention.
- **RL module** (`RL_Module/`): a synthetic-learner tutoring MDP (Gymnasium) and a masked deep Q-network policy (Stable-Baselines3). The policy is compared with a rule-based expert and a random policy.

## Reproducing the paper

### FER results (Tables 5–8, Fig 4)
- **Reported model:** `FER_Module/exp38_multilabel_resnet_se_bilstm2_attention_24frames/`. This folder holds the code and the exact test predictions, training log and reports behind the tables. Training ran on a Kaggle T4 GPU; see the folder's README.
- **Trained weights:** `best_model.pt` (123 MB) is not in git. Download it from Zenodo: [doi.org/10.5281/zenodo.25012073](https://doi.org/10.5281/zenodo.25012073). Load it with `ResNet50SEBiLSTM2AttentionMultilabel` in `FER_Module/exp38_multilabel_resnet_se_bilstm2_attention_24frames/src_exp38/model_exp38.py`.
- **Engagement re-binarisation (level 3 only):** `FER_Module/exp42_engagement_level3/`.
- **Compared models and earlier experiments:** `FER_Module/experiments/`. Its README lists which folder gives each row of Tables 5, 6 and 8.
- **Data:** DAiSEE must be obtained from its authors under the DAiSEE licence. Frames and labels are not redistributed here.

### RL results (Tables 9–10, Figs 5–7)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r RL_Module/requirements.txt
# Configurations A and B: train DQN (10 seeds), select checkpoints, evaluate, test generalisation
python -m RL_Module.final_thesis_comparison --phase all --no-import-legacy
# DQN vs rule-based expert vs random, Welch t-tests with Holm correction
python -m RL_Module.final_thesis_algorithm_comparison --phase all
```
Results are written to `RL_Module/final_thesis_comparison/` and `RL_Module/figures/final_thesis_algorithm_comparison/`. On a laptop CPU a full run takes about 30–40 minutes.

### Figures
```bash
python paper/figures_src/make_diagrams.py   # Figs 1-3
python paper/figures_src/make_charts.py     # Figs 4-7 (needs the outputs above)
```

## Notes
- **Action masking:** Stable-Baselines3 DQN has no native masking. `RL_Module/agents/dqn_agent.py::MaskedDQN` applies the admissibility mask at action-selection time, so the replay buffer always stores the executed action.
- **Seeds:** checkpoint-selection episodes use reset seeds offset by `VAL_SEED_OFFSET` (in `RL_Module/config.py`), so they never overlap the evaluation episodes.

## Licence and citation
The code is released under the MIT Licence (see `LICENSE`). This licence covers the code only, not the DAiSEE dataset, which keeps its own licence. Please cite the article if you use this code.
