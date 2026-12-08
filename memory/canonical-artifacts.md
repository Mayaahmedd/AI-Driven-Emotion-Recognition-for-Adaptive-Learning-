---
name: canonical-artifacts
description: Which experiment folders hold the thesis's reported FER and RL results
metadata:
  type: project
---

The thesis's **reported FER model is exp38** (`RESULTS/exp38_multilabel_resnet_se_bilstm2_attention_24frames (1)/`), NOT exp39. exp39 (`FER_Module/exp39_..._mtcnn`) is the same architecture + MTCNN face cropping — a variant, not the headline. The reported **RL** results live in `RL_Module/` (not `RL_Module copy/`): `figures/final_thesis_algorithm_comparison/` (DQN vs Rule vs Random) and `final_thesis_comparison/` (Config A canonical vs B mixed population).

Verified headline numbers: FER Macro F1 0.453 (val peaks epoch 1 at 0.512). RL Config B DQN gain 0.548 vs Rule 0.460 vs Random 0.414; main RL runs use `USE_REAL_FER=False` (affect from simulator, not the FER net — no end-to-end eval).

**Why:** the defense audit was initially written calling exp39 canonical; user corrected this. **How to apply:** when discussing thesis results, cite exp38 for FER and RL_Module for RL. See [[DEFENSE_AUDIT]] in repo root.
