# Thesis Defense-Readiness Audit
**AI-Driven Emotion Recognition for Adaptive Learning**
Two-stage system: (1) FER perception on DAiSEE → (2) DQN tutoring policy in a synthetic-student simulator.

> This document is an examiner-style audit produced from the thesis chapters and the source code. It is written to be *adversarial* in places on purpose — the goal is to surface everything an examiner could attack so you walk in already knowing the answer.

> **Verification note (2026-06-12).** Every number and constant below was re-checked against the two artefacts you identified as canonical: the FER results in `RESULTS/exp38_multilabel_resnet_se_bilstm2_attention_24frames (1)/` and the RL code in `RL_Module/`. The headline FER metrics match exp38's `test_report.json` to the digit (Macro 0.453, eng 0.975, bor 0.358, conf 0.224, frus 0.255). All RL constants match `RL_Module/config.py` and `RL_Module/mdp_definition.py`.
>
> **One correction propagated through this doc:** the *reported* FER model is **exp38** (`exp38_multilabel_resnet_se_bilstm2_attention_24frames`), **not exp39**. `exp39` is a *separate, real* variant in `FER_Module/exp39_multilabel_resnet_se_bilstm2_attention_mtcnn` — same architecture but with **MTCNN face cropping** added. If an examiner opens the repo: **exp38 = the numbers in your thesis; exp39 = an MTCNN-preprocessing ablation.** Be precise about which you are reporting. The canonical model definition to recite is `src_exp38/model_exp38.py` (dropout **0.5**, 2-layer BiLSTM hidden 256, SEBlock1D on the pooled 2048-D vector, single-head additive temporal attention).

---

## 1. Executive Summary

### 1.1 What the system is, end to end
You built an **affect-aware intelligent tutoring system (ITS)** in two decoupled stages that are validated independently and connected by a defined software interface (`FERAdapter`):

1. **Perception stage (FER module).** Takes a 10-second webcam clip, samples it to **T = 24 frames**, and predicts **four binary academic-affect labels** — Boredom, Engagement, Confusion, Frustration — that may **co-occur** (multi-label, four independent sigmoids). Architecture: **ResNet-50 (ImageNet, fine-tuned) → Squeeze-and-Excitation channel gating → 2-layer BiLSTM (256/direction) → temporal-attention pooling → MLP head → 4 sigmoid logits**, with **per-label decision thresholds** tuned on validation. Trained/evaluated on the official DAiSEE splits.

2. **Decision stage (RL module).** Formulates tutoring as an **MDP/POMDP** solved by a **Deep Q-Network (Stable-Baselines3)**. State = `(knowledge k, engagement e, frustration f, confusion c, boredom b, emotion_id ι)`. Eight pedagogical actions. A **multi-objective reward** combines Hake's normalised learning gain with affect-regulation terms. The environment is a **synthetic-student simulator** (10,000 heterogeneous learners) whose cognitive/affective dynamics are inherited from published theory. Trained over 10 seeds; compared to a **rule-based expert tutor** and a **random** policy.

### 1.2 Data flow (input → output)
```
Webcam clip (10s)
  → offline frame extraction (16 JPEGs/clip)
  → per-batch resample to 24 indices via np.linspace(0,15,24).astype(int)  (repeats frames)
  → BGR→RGB, resize 224×224, /255, ImageNet mean/std normalise
  → ResNet-50 per-frame 2048-D features  [B·T,2048] → [B,T,2048]
  → SE channel re-weighting (per-frame)
  → 2-layer BiLSTM → [B,T,512]
  → temporal attention pooling → [B,512]
  → MLP head → 4 logits → sigmoid → 4 probs
  → per-label thresholds (0.30 bor / 0.10 eng / 0.60 conf / 0.60 frus)
  → 4 binary affect labels  a_t ∈ {0,1}^4
        │  (FERAdapter)
        ▼
RL observation o_t = (k, e, f, c, b, ι)   [difficulty d is HIDDEN]
  → DQN MLP [64,64] → Q-values over 8 actions
  → action mask (-∞ on inadmissible) → argmax/ε-greedy/softmax
  → action a_t
  → simulator transition P(s'|s,a): IRT correctness → mastery update → AR(1) affect → emotion discretisation
  → reward r_t (clipped to [-1,1])
  → next state, repeat (≤50 steps/episode)
```
**Critical caveat the thesis states explicitly:** the main RL experiments run with `USE_REAL_FER=False`. The affect channel comes from the *simulator*, not from the FER network. The end-to-end webcam→tutoring loop is **never evaluated quantitatively**. The two stages are validated separately and the integration is architectural, not empirical.

### 1.3 Major design decisions (and the one-line justification you must own)
| Decision | Why | Where to defend it |
|---|---|---|
| Multi-label (4 sigmoids) not single-label | Affect states co-occur; adaptation needs "engaged AND confused" | §Methodology dataset; results single-vs-multi |
| Ordinal {0,1,2,3}→binary at ≥2 | Follows Malekshahi et al.; gives present/absent per state | Eq. binary_mapping |
| ResNet-50 backbone | Stable ImageNet transfer; reproducible on commodity GPU | architecture table |
| SE + temporal attention | Channel + time re-weighting on small data | architecture table |
| **Macro F1 as primary metric** | Only metric that doesn't let engagement majority hide minority collapse | results discussion pt.1 |
| 3-level imbalance handling (oversample + weighted BCE + threshold tuning) | No single level suffices; double-correction over-corrects | results pt.2 |
| DQN (value-based) not PPO | Discrete action space, sample-efficient, SB3 reference | RL method |
| Synthetic students | Ethical/safe offline policy development | ethics section |
| Theory-inherited environment | Agent learns only to *act*; no new cognitive model proposed | Table 4.3/4.4 |
| Mixed-population training (Config B) is the recommended system | Generalises upward to canonical learner; canonical-only overfits | robustness section |

---

## 2. Theory Checklist
For each theory: concept, definition, why used, equation, assumptions, limitations, likely questions.

### 2.1 Convolutional Neural Networks / Residual Learning (ResNet-50)
- **Definition.** Deep CNN with residual ("skip") connections `y = F(x) + x` that let gradients flow through 50 layers without vanishing.
- **Why.** Per-frame spatial feature extractor; ImageNet pretraining transfers low/mid-level visual features to faces.
- **Equation.** Residual block: `y = F(x, {W_i}) + x`.
- **Assumptions.** Target domain (faces in study conditions) shares useful structure with ImageNet; 224×224 RGB input.
- **Limitations.** ImageNet is object-centric, not face/affect-centric; backbone scaling doesn't help on only 5,358 clips (your own finding).
- **Likely Qs.** *Why ResNet-50 and not a face-specific backbone (VGG-Face, AffectNet-pretrained)? Why did heavier backbones (EfficientNetV2, 3D-DenseNet) not win?*

### 2.2 Transfer Learning & Fine-Tuning
- **Definition.** Initialise from ImageNet weights, then update all weights end-to-end at a small LR (5e-5).
- **Why.** Tiny labelled affect dataset; training from scratch would overfit.
- **Assumptions.** Pretrained features are near-optimal; small LR avoids catastrophic forgetting.
- **Limitations.** Your val Macro F1 *peaks at epoch 1* — implies most signal is already in the frozen-ish features and little is genuinely learned. (See Weakness §8.)
- **Likely Qs.** *If the best checkpoint is epoch 1, did the temporal stack and SE actually learn anything, or are you reporting "ImageNet features + threshold tuning"?*

### 2.3 Squeeze-and-Excitation (channel attention)
- **Definition.** Learns a per-channel gate `s = σ(W2·ReLU(W1·z))`, rescales features `x̃ = s ⊙ x`.
- **Why.** Emphasises informative feature channels.
- **Equation.** `z` = channel descriptor; reduction ratio 16 → hidden = max(2048/16,64)=128.
- **Implementation nuance (audit).** In your code the SE block operates on the **already global-average-pooled 2048-D per-frame vector** (`SEBlock1D` on `[B,T,D]`), i.e. it is a learned channel-gating MLP, **not** the classic SE applied to conv feature maps before pooling. This is valid but is *not* canonical SE — say so if asked.
- **Likely Qs.** *Where exactly is SE applied? Did you ablate it? What does it buy you in Macro F1?*

### 2.4 LSTM / BiLSTM (temporal modelling)
- **Definition.** Recurrent gated cell (input/forget/output gates + cell state) capturing long-range temporal dependencies; bidirectional reads the sequence forward and backward.
- **Why.** Affect unfolds over time within a clip.
- **Equations.** Standard LSTM gate equations (`f_t, i_t, o_t = σ(...)`, `c_t = f_t⊙c_{t-1}+i_t⊙c̃_t`).
- **Assumptions.** 24 frames carry temporal information; but many are **repeated** (16→24 nearest-neighbour), reducing genuine temporal content.
- **Likely Qs.** *You upsample 16 real frames to 24 with repeats — what temporal information does the BiLSTM actually see beyond 16 frames? Why did T=24 beat T=16 if 8 frames are duplicates?* (Your answer: empirical val Macro F1; be honest it's an empirical, not principled, gain.)

### 2.5 Attention (temporal pooling)
- **Definition.** Learns softmax weights over time steps; clip vector = weighted sum. Additive (Bahdanau-style) single-head: `score=W2·tanh(W1·h_t)`.
- **Why.** Not all frames equally informative; weighted pooling beats mean/last pooling.
- **Likely Qs.** *Single-head additive attention vs the legacy "last-timestep" model in `src/models/model.py` — which did you actually report?* (Answer: the SE+attention **exp38** model, `model_exp38.py`. The bare `model.py` is legacy; exp39 is the same model + MTCNN cropping.)

### 2.6 Multi-label classification & sigmoid/BCE
- **Definition.** Each label an independent Bernoulli; sigmoid per logit; BCE per label.
- **Equation.** `BCEWithLogits` with per-label `pos_weight` clipped to [0.5, 6.0].
- **Assumptions.** Label independence (questionable — boredom & engagement are near-mutually-exclusive).
- **Likely Qs.** *You assume label independence, but engagement and boredom are antagonistic — does that violate the modelling assumption?*

### 2.7 Markov Decision Process / POMDP
- **Definition.** `M=(S,A,P,R,γ)`; Markov property: next state depends only on current state+action. POMDP adds hidden state observed via `o_t`.
- **Why.** Tutoring = sequential decisions under uncertainty; difficulty `d` is latent → POMDP framing.
- **Assumptions.** Markov property holds on your 6-D state; transitions stationary.
- **Limitation / key tension.** You **claim a POMDP** (hidden difficulty) but solve it with a **memoryless feed-forward DQN** on the current observation. A true POMDP needs a belief state / recurrence. You partially patch this with the hand-crafted "persistent-frustration steps" v7 channel. (See §4 and Weakness §8.)
- **Likely Qs.** *If it's genuinely partially observable, why is a memoryless DQN adequate? Isn't this an MDP approximation of a POMDP?*

### 2.8 Q-Learning / Bellman optimality
- **Definition.** Learn `Q*(s,a)` = expected discounted return of taking `a` then acting optimally.
- **Bellman optimality.** `Q*(s,a) = E[r + γ max_{a'} Q*(s',a')]`.
- **Why.** Off-policy value learning over a discrete action set.
- **Assumptions.** Stationary MDP, sufficient exploration, function-approximation convergence (no guarantee with deep nets).
- **Likely Qs.** *State the Bellman equation. Why is tabular Q-learning infeasible here?* (Continuous 5-D + categorical state.)

### 2.9 DQN (function approximation + replay + target net)
- **Definition.** Q-learning with a neural net `Q(s,a;θ)`, **experience replay** (decorrelate samples), and a **target network** `Q⁻(θ⁻)` (stabilise the bootstrap target).
- **Equations.** Target `y_t = r_t + γ max_{a'} Q⁻(s_{t+1},a';θ⁻)`; loss `L(θ)=E_B[smoothL1(y_t − Q(s_t,a_t;θ))]`.
- **Assumptions.** Replay i.i.d.-ish sampling; target net frozen between hard copies (every 2,000 steps).
- **Likely Qs.** *Why a target network? Why replay? Why Huber/smooth-L1 over MSE? What is your γ and what does it mean?* (γ=0.99 → ~100-step effective horizon, but episodes cap at 50.)

### 2.10 Item Response Theory (1PL/Rasch-like correctness)
- **Definition.** `P(correct|k,d) = σ(β(k − αd))`, β=3 discrimination, α=1 difficulty scale.
- **Why.** Maps mastery vs difficulty to a response probability.
- **Likely Qs.** *Is this IRT or just a logistic? You sample correctness but α=1, β=3 are fixed and ungrounded — where do they come from?* (Tunable defaults; not fit to data.)

### 2.11 Saturating ("productive failure") mastery dynamics
- **Definition.** `k_{t+1}=clip(k_t + g_t(1−k_t) − δ_t + η_t)`, with `g_t = g_base(a)·γ_s·κ(correct)`.
- **⚠ The big one.** In code `GAIN_INCORRECT_FACTOR=1.0`, `GAIN_CORRECT_FACTOR=0.1` → on the *multiplier* alone, an incorrect answer scales knowledge gain 10× a correct one. Framed as "productive failure" (Guzmán & Cruz-Mercado). This is counterintuitive and an examiner will press hard. (See Weakness §8, item B.)
- **The actual update (verified, `student_model.py:194`):** `k' = clip01(k + gain·(1−k) − decay + noise)`, where `gain = base_gain · γ_s · factor`. **Three facts blunt the reward-farming attack — memorise them:**
  1. **`base_gain` caps everything and is action-specific.** It is 0.05–0.06 for teaching actions (hint/scaffold/simplify/harder/explanation) and **exactly 0.0 for `encouragement`, `break`, and `no_action`** (`ACTION_EFFECT_SPECS`). So the policy *cannot* farm Δk by stalling — the "do-nothing" actions yield zero knowledge gain regardless of correctness. The 10× factor only modulates actions that already deliver content.
  2. **Incorrect answers carry a decay penalty that correct ones don't:** `decay = λ_s·0.01·(1−persistence)` is subtracted only when `correct=False`. Net gain from a wrong answer is therefore *not* simply 10× the right-answer gain.
  3. **Affect penalties dominate the reward, not Δk.** Inducing failure pushes mismatch `m=d−k>0.3`, which drives frustration/confusion targets up (`_mismatch_effects`), which the reward subtracts (`−w_f f − w_c c`), and risks the persistent-frustration penalty (Π=1.0) and dropout termination. Reward is clipped to [−1,1], so a small Δk bump cannot outrun a large affect penalty.
- **The honest concession:** the *intent* is that struggling on a hard-but-tractable item teaches more than coasting on an easy correct one — but the 10× number itself is a tunable choice, not fit to data, and the `base_gain=0.06` comment ("nearly equal gains") on `explanation` shows even you were calibrating toward parity. Own it as a modelling assumption, not an empirical law.
- **Likely Qs.** *Your learner gains more knowledge from wrong answers than right ones — justify that. Doesn't this let the policy exploit failure to farm reward via Δk?* (Answer: no — base_gain=0 on idle actions, decay on incorrect, and affect penalties + clipping make failure-farming reward-negative; show the three facts above.)

### 2.12 AR(1) affect persistence (Henke et al.)
- **Definition.** `x_{t+1}=clip(λ_x·x_t + (1−λ_x)·τ_x(a,m) + ε)`. λ_f=0.69, λ_e=0.60, λ_c=0.47, λ_b=0.36.
- **Why.** Emotions decay toward a target rather than reset each step.
- **Assumptions.** First-order Markov affect; coefficients "empirically derived" (from Henke; but the targets τ are your own action-effect table).
- **Likely Qs.** *Where do the λ values come from? Are they from Henke's empirical data or tuned?*

### 2.13 Flow Theory / Challenge-Skill balance (Csikszentmihalyi)
- **Definition.** `m_t = d_t − k_t`; `m≫0` too hard (frustration/confusion), `m≪0` too easy (boredom), `|m|≤0.3` flow.
- **Likely Qs.** *Why 0.3 as the flow band width?* (Tunable, ungrounded constant.)

### 2.14 Control-Value Theory of academic emotions (Pekrun)
- **Definition.** Four academic emotions arise from appraisals of control and value; here used as the 4-class taxonomy and to interpret policy behaviour (control restoration under negative affect).
- **Likely Qs.** *You only use 4 of Pekrun's emotions and reduce CVT to a taxonomy — is that faithful to the theory?*

### 2.15 Hake's normalised learning gain
- **Definition.** `Δk_norm = (k_{t+1}−k_t)/(1−k_t)` — fraction of *remaining* headroom captured.
- **Why.** Standard education metric; both reward term and evaluation metric.
- **Likely Qs.** *Using the same quantity as both the optimisation target and the headline evaluation metric — isn't that circular?* (Yes; flag it.)

### 2.16 Multi-objective / scalarised reward (Kong et al.; Hernández utility aggregation)
- **Definition.** Linear weighted sum of cognitive + affective terms, then clipped.
- **Equation.** `r = clip_{[-1,1]}(w_k Δk_norm + w_e e − w_f f − w_b b − w_c c − w_f Π·𝟙[φ] − ρ·𝟙[struggle])`, weights `(0.35,0.20,0.15,0.15,0.15)`.
- **Assumptions.** Objectives commensurable on one scale; fixed weights express the designer's value trade-off.
- **Likely Qs.** *How did you choose the weights? Linear scalarisation hides Pareto trade-offs — why not a Pareto/constrained formulation?* (Weights from a reward-weight ablation = BALANCED_2 preset.)

---

## 3. FER Deep Dive

### 3.1 Dataset (DAiSEE)
- **What.** ~9,068 (text says ~9,068; splits sum 5,358+1,429+1,784=8,571) 10-s webcam clips, 4 ordinal affect labels each, official train/val/test splits.
- **Implementation.** Frames pre-extracted (16/clip) to JPEG; CSVs drive loading; official splits respected; **val used for epoch selection AND threshold tuning** (test held out).
- **Defense Qs.** *DAiSEE is recorded in controlled "study-like" conditions — does that limit ecological validity for real classrooms? What's the subject overlap across splits (identity leakage)? Why does 9,068 not equal your split sum?*

### 3.2 Labels (ordinal → binary, multi-label)
- **Rule.** intensity ∈{0,1}→0, {2,3}→1, applied to all 4 states (Malekshahi policy extended from engagement to all four).
- **Effect.** Engagement positive prevalence ≈95%; frustration positive ≈4.5%, confusion ≈8.8% — severe imbalance.
- **Defense Qs.** *Malekshahi only validated this threshold for engagement — what is your justification for applying ≥2 uniformly to confusion/frustration? Did you try ≥1 or ≥3?*

### 3.3 CNN architecture
- Covered in §2.1–2.6. **Audit point:** multiple model files exist — `src/models/model.py` (single-layer LSTM, dropout 0.3, **last-timestep** pooling, **no SE, no attention**) is legacy; the **reported** model is `RESULTS/exp38_.../src_exp38/model_exp38.py` (ResNet-50 → SEBlock1D → 2-layer BiLSTM(256, dropout **0.5**) → single-head additive temporal attention → MLP head). A near-identical `exp39` exists that adds **MTCNN face cropping** as preprocessing. **Know that exp38 is canonical** for the thesis numbers; if an examiner opens the repo and finds `model.py` or exp39, say immediately that one is legacy and the other is the MTCNN variant.
- **Defense Qs.** *Walk me through the tensor shapes. Why bidirectional? Parameter count? Where does overfitting enter?*

### 3.4 Transfer learning & 3.5 Fine-tuning
- ImageNet weights via `ResNet50_Weights.DEFAULT` (= IMAGENET1K_V2) in exp38, full fine-tune, LR 5e-5, AdamW, wd 1e-5, grad-clip 5.0, batch 4, ≤12 epochs, early stop patience 4 on val Macro F1, ReduceLROnPlateau (0.5, patience 2). **Note (verified):** the best checkpoint is **epoch 1** (val Macro F1 0.5117; epochs 2–4 are lower at 0.499/0.500/0.498 while train loss keeps dropping 0.76→0.58) — confirms the epoch-1-peak / mild-overfitting point in §2.2 and the Results audit.
- **Defense Qs.** *Batch size 4 is tiny — how does that interact with BatchNorm in ResNet-50 (running stats noisy)? Did you freeze BN?*

### 3.6 Threshold tuning
- Per label, grid 0.10–0.70 step 0.05, pick threshold maximising **val** F1; thresholds from best-Macro-F1 checkpoint frozen at test. Final: bor 0.30 / eng 0.10 / conf 0.60 / frus 0.60.
- **⚠ Defense Q (important).** Engagement threshold 0.10 with 95% positive prevalence → **recall = 1.000** = essentially "always predict engaged." So engagement F1 0.975 ≈ majority-class predictor, and it inflates Micro/Weighted/Samples F1. *Be ready to concede this and pivot to Macro F1.*

### 3.7 Loss functions
- Multi-label: `BCEWithLogitsLoss` + per-label `pos_weight = clip(neg/pos, 0.5, 6.0)`.
- Single-label baselines: CE / focal CE.
- **Defense Qs.** *Why clip pos_weight at 6.0? With frustration at ~4.5% prevalence, true neg/pos ≈ 21 — clipping to 6 deliberately under-weights the rarest class. Justify.*

### 3.8 Evaluation metrics
- Per-label accuracy, precision, recall, F1; Macro/Micro/Weighted/Samples F1.
- **Macro F1 = primary.** Final: Macro 0.453, Micro 0.724, Weighted 0.798, Samples 0.746, mean label acc 0.782. Per-label F1: eng 0.975, bor 0.358, conf 0.224, frus 0.255.
- **Defense Qs.** *Per-label accuracy 0.911 on frustration but F1 0.255 — explain why accuracy is meaningless here.* (95.5% negatives.)

---

## 4. Reinforcement Learning Deep Dive

### 4.1 MDP formulation
- `M=(S,A,P,R,γ=0.99)`. State Eq: `s_t=(k,e,f,c,b,ι)∈[0,1]^5×{0,1,2,3}`. Latent difficulty `d` not in observation → POMDP.
- **Q.** *Justify γ=0.99 when episodes are ≤50 steps (effective horizon ~100 > episode length).*

### 4.2 States
- 6-D observation (v6); optional 7th channel = normalised consecutive persistent-frustration steps (v7).
- **⚠ Audit.** `emotion_id` (categorical 0–3: confused/bored/frustrated/engaged) is fed to the MLP as a **raw float**, imposing a false ordinal ordering (confused<bored<frustrated<engaged). Should arguably be one-hot. Also note it is **redundant** with the 4 continuous affect channels (it's a deterministic threshold function of them).
- **Q.** *Why feed a categorical as a scalar? Isn't emotion_id redundant given f,c,b are already in the state?*

### 4.3 Actions
- 8 discrete: hint, scaffold, encouragement, simplify, harder, break, explanation, no_action.
- Each maps to an affect-target modulation vector in `ACTION_EFFECT_SPECS`.
- **Admissibility mask (3 constraints, priority order):** (1) cooldown suppression; (2) block `harder_problem` when frustration>0.6 or emotion=frustrated; (3) under persistent frustration only EMERGENCY actions {hint,scaffold,encouragement,break} allowed.
- **Q.** *The action-effect table is hand-authored — doesn't it encode the "correct" pedagogy the DQN then "discovers"? How is that not circular?*

### 4.4 Rewards
- See §2.16. Weights (0.35,0.20,0.15,0.15,0.15); persistent penalty Π=1.0 (applied as w_f·Π); no-action struggle penalty ρ=0.02 (thresholds conf/frus>0.40); clipped [-1,1].
- **Q.** *Engagement term is always additive (w_e·e>0) so most rewards are positive — does this bias the policy toward engagement-maximising rather than learning?*

### 4.5 Q-learning / 4.6 Bellman — see §2.8.

### 4.7 DQN — see §2.9. Net `[64,64]` MLP, SB3 `MlpPolicy`.

### 4.8 Replay buffer
- Capacity 100,000 (SB3 default is 1e6); train_freq=4; batch 64.
- **Q.** *Buffer 100k vs 50k total training steps — so the buffer never evicts; you replay the entire history. Intentional?*

### 4.9 Target network
- Hard copy every 2,000 steps.

### 4.10 Exploration strategy
- Linear ε-greedy 1.0→0.05 over **first 30%** of training (`exploration_fraction=0.3`). **Code comment says "10%" — that comment is WRONG; the value is 0.3 = 30%.** Thesis text correctly says 30%.
- **⚠ Major audit point — masking during training vs eval.**
  - *At eval/`predict()`*: inadmissible actions get Q=−∞ (proper masking).
  - *During training*: SB3 DQN has **no native masking**. `DQNSafeEnv` intercepts a masked action and **resamples uniformly at random among admissible actions**. So the executed action (stored in replay) can differ from the Q-greedy/ε action, and the resampling is *uniform*, not Q-weighted. This is a legitimate but non-standard masking scheme — be ready to explain that the policy learns Q-values only for admissible (s,a) it actually executes.
- **Q.** *How does the DQN learn that a masked action is bad if it's never executed? Does masking at eval but not (properly) at train create a train/test policy mismatch?*

### 4.11 Hyperparameters & provenance
- LR 5e-4, batch 64, buffer 100k, γ 0.99, train_freq 4, target update 2000, ε 1→0.05 over 30%, net [64,64], 50k steps/seed, 10 seeds, 1,000 eval episodes/seed, 50 steps/episode.
- Provenance table classifies each as literature / SB3-default / experimental / **empirically tuned** (reward weights, Π, ρ). Good practice — examiners like this transparency.

---

## 5. Code Audit (findings)

### Hidden assumptions
- **A1.** RL affect comes from the simulator, not FER (`USE_REAL_FER=False`). The headline RL results say nothing about real perception.
- **A2.** Label independence in FER (sigmoids) vs antagonistic engagement/boredom.
- **A3.** `emotion_id` ordinal encoding assumes a meaningful ordering among 4 classes.
- **A4.** Markov property assumed on a 6-D projection of a system with hidden difficulty + AR(1) affect memory.
- **A5.** ResNet-50 BatchNorm at batch size 4 — running statistics assumed adequate.

### Hard-coded values (you must be able to justify each)
- FER: thresholds {0.30,0.10,0.60,0.60}; pos_weight clip [0.5,6.0]; T=24; oversample multipliers ×1/×2/×3/×4; LR 5e-5; batch 4; 12 epochs.
- RL: γ=0.99; reward weights (0.35,0.20,0.15,0.15,0.15); flow band ±0.3; λ_{f,e,c,b}=0.69/0.60/0.47/0.36; IRT β=3,α=1; persistent-on 0.7 / off 0.5 / 3 steps; dropout 5 steps; harder-block frustration 0.6; emotion discretisation f>0.6,c>0.5,b>0.5; mastery-complete 0.95; **GAIN_CORRECT=0.1, GAIN_INCORRECT=1.0**.
- Hard-coded Kaggle paths in `train_exp39.py` (`/kaggle/input/...`, `/kaggle/working/...`) — not portable; reproducibility depends on that environment.
- In simulation, FER confidence is hard-coded (0.85, or 0.80–0.95 in `emotion_from_state`).

### Important implementation details
- `emotion_from_state` (the synthetic Rule A discretisation) is a **priority cascade**: frustration>0.6 → confusion>0.5 → boredom>0.5 → else engaged. This sits in `fer_adapter.py` and `student_model` neutral logic.
- Episode termination: k≥0.95 (success) | persistent-frustration flag ≥5 consecutive steps (dropout) | 50 steps (truncation).
- `DQNSafeEnv` uniform resampling of masked actions (§4.10).
- Two FER model definitions (legacy `model.py` vs canonical `exp39`).

### Potential bugs / inconsistencies
- **B1.** `config.py` comment "epsilon decay over first 10% of training" contradicts the value `0.3`. Cosmetic but an examiner who reads code will catch it.
- **B2.** Methodology says evaluation CIs are **"normal-approximation 95% CI (x̄±1.96 s/√n)"**; results-table caption says **"95% bootstrap confidence intervals."** Pick one story — they are different procedures.
- **B3.** `reward_function.py` default `wc` fallback is 0.05 and `wb` 0.10, but the active preset BALANCED_2 sets both to 0.15 — defaults are inconsistent with the reported preset (only matters if weights dict is ever incomplete; in practice the preset always supplies all five).
- **B4.** `persistent_steps_from_vec` hard-codes dropout horizon 5 ("default; env uses config") — an inverse that can desync from `PERSISTENT_FLAG_DROPOUT_STEPS` if that constant changes.
- **B5.** Abstract has grammar/typos ("state incorporates", "To address of incomparable evaluation") — fix before submission.

### Design decisions you must be ready to justify
1. Productive-failure learning rule (incorrect > correct gain). **#1 risk.**
2. Beating a hand-crafted baseline inside a simulator you designed (circularity).
3. Tuning reward weights + emotion thresholds on validation rollouts "to maximise cumulative reward" — optimising on the same signal you report.
4. POMDP claim solved with a memoryless DQN.
5. Two-stage decoupling with no end-to-end evaluation.

---

## 6. Results Audit

### Table: Single-label DAiSEE (Tab. 5.1)
- **Meaning.** Every single-label model collapses to engagement (best 0.702 acc / 0.311 Macro F1; minority F1 0.12–0.16). SVMs go to ~0 minority F1.
- **Why.** 95% engagement prevalence + cross-entropy/softmax reward majority prediction.
- **Weakness.** Confirms the metric trap, not model quality.
- **Alt interpretation.** The "win" of multi-label over single-label is partly definitional (different task), as the thesis admits — they are not numerically comparable.

### Table: Multi-label DAiSEE (Tab. 5.2) — headline FER
- **Meaning.** [OURS] Macro F1 0.453 is the top entry; ShuffleNetV2+SE 0.445 close behind; EfficientNetV2/3D-DenseNet ~0.379.
- **Why OURS wins.** Joint imbalance handling + threshold tuning, not backbone power (heavier nets lose).
- **Weakness.** 0.453 is low in absolute terms; margin over ShuffleNet (0.008) is within plausible seed noise — **no variance/CI is reported for FER**, so "highest" is a single-run claim.
- **Alt interpretation.** Threshold tuning (cheap, post-hoc) explains most of the gap; the architecture contribution is small.

### Per-label results (Figs per-label / overall)
- Engagement F1 0.975 = near-majority predictor (threshold 0.10, recall 1.0). Boredom 0.358 (recall-favoured, precision 0.239). Confusion 0.224 (157 pos), frustration 0.255 (80 pos).
- **Weakness.** The two pedagogically most actionable negative states (confusion, frustration) are barely detected; tiny positive counts → high variance, fragile numbers.

### Training curves (Fig training)
- Val Macro F1 peaks **epoch 1** (0.5117), train loss keeps falling → mild overfitting; early stop picks epoch 1.
- **Alt interpretation (the dangerous one).** The network learns almost nothing beyond ImageNet features; "training" is mostly threshold calibration. Test (0.453) < val peak (0.512) is consistent with little generalisable temporal learning.

### Table: RL headline (Tab. 5.x main results)
- **Meaning.** DQN > Rule > Random on learning gain, reward, success, in both populations. Config B: DQN gain 0.548 vs Rule 0.460 vs Random 0.414; d 2.01–3.05; p_Holm<1e-2.
- **Why.** DQN integrates cognitive+affective signals over a multi-step return; rule waterfall commits early; random is unstructured.
- **Weakness.** (i) All inside the author's simulator. (ii) Cohen's d computed across **seed means** with n=10 — seed variance is tiny (CoV ~0.11), so d is huge almost by construction; **d here measures simulator determinism, not educational effect size.** (iii) The rule baseline's thresholds were *not* tuned against the DQN (header: "fixed — not tuned vs DQN"), so the comparison may flatter the DQN.
- **Alt interpretation.** A learned policy will of course out-score a fixed heuristic on the very reward it optimises, in the environment it was trained on.

### Robustness / generalisation (Figs D)
- CoV 0.112 (Config B); no degenerate seeds; no dropout terminations. Config A (canonical) overfits (+0.049 transfer gap every seed); Config B transfers upward to canonical (0.607).
- **Weakness.** "Generalisation" is only across *simulator personality parameters*, not across *different dynamics models* or real data. It does not establish sim-to-real transfer.

### Policy heatmap (Fig E)
- Scaffold on 90% of confused, harder on 99% of bored, encouragement on 74% of frustrated; scaffold (31.7%) + harder (45.6%) dominate.
- **Weakness.** Two actions cover ~77% of behaviour — borderline policy concentration. The "interpretability" matches your own action-effect table by construction.

### Coverage matrix (Tab. 5.x 7/7)
- **Meaning.** Only your system covers all 7 design dimensions (DQN, Edu/ITS, synthetic students, knowledge model, emotion model, RL adaptation, FER–RL integration).
- **Weakness.** The 7 dimensions are *chosen by you* and the FER–RL integration column is the one nobody else has — but yours is also **not empirically closed-loop**. The matrix is qualitative; an examiner can argue the criteria are gerrymandered to yield 7/7.

---

## 7. Critical Defense Questions

### 7.1 Fifty "easy" questions (definitions / what-did-you-do)
1. What are the four affect labels? 2. What dataset? 3. How many clips/splits? 4. What does multi-label mean here? 5. Backbone? 6. Why ResNet-50? 7. What is transfer learning? 8. What is fine-tuning? 9. What is an SE block? 10. What is a BiLSTM? 11. Why bidirectional? 12. What is temporal attention? 13. How many frames per clip? 14. Input tensor shape? 15. Output shape? 16. Loss function? 17. What is BCE? 18. What is pos_weight? 19. What is a sigmoid? 20. What is Macro F1? 21. Micro vs Macro vs Weighted F1? 22. Why is accuracy misleading here? 23. What is precision/recall? 24. What are your per-label thresholds? 25. Why tune thresholds? 26. Optimiser? 27. Learning rate? 28. Batch size? 29. What is early stopping? 30. What is an MDP? 31. Define S, A, P, R, γ. 32. What is your action space? 33. What is your reward? 34. What is Q-learning? 35. What is a DQN? 36. What is a replay buffer? 37. What is a target network? 38. What is ε-greedy? 39. What is γ and your value? 40. What is the Bellman equation? 41. What is Hake's normalised gain? 42. How many synthetic students? 43. How many seeds? 44. What are the baselines? 45. What is the action mask? 46. What ends an episode? 47. What is flow theory? 48. Who is Pekrun? 49. What is the IRT correctness model? 50. What does USE_REAL_FER=False mean?

### 7.2 Fifty "medium" questions (justify a choice)
1. Why multi-label over single-label? 2. Why map ≥2→positive? 3. Why extend Malekshahi's engagement threshold to all states? 4. Why T=24 if 16 are real? 5. Why batch size 4 (and BN implications)? 6. Why LR 5e-5? 7. Why clip pos_weight at [0.5,6.0]? 8. Why does your best checkpoint occur at epoch 1? 9. Why is engagement F1 0.975 not impressive? 10. Why are confusion/frustration so hard? 11. Why use Macro F1 as primary? 12. Why retrain all baselines from scratch? 13. Why did heavier backbones lose? 14. Why oversample ×1/2/3/4 specifically? 15. Why does double-correction (WRS+WBCE) fail? 16. Why threshold tuning is the cheapest win? 17. Why DQN and not PPO? 18. Why net [64,64]? 19. Why γ=0.99 with 50-step episodes? 20. Why target update every 2000 steps? 21. Why ε over 30%? 22. Why buffer 100k? 23. Why reward weights (0.35,0.20,...)? 24. How did you tune the weights? 25. Why clip reward to [-1,1]? 26. Why these λ persistence values? 27. Why IRT β=3, α=1? 28. Why flow band ±0.3? 29. Why is difficulty hidden? 30. Why call it a POMDP? 31. Why a memoryless DQN for a POMDP? 32. Why the v7 persistent-frustration channel? 33. Why feed emotion_id as a scalar? 34. Why 10,000 students? 35. Why 10 seeds and 1,000 eval episodes? 36. Why the action mask constraints? 37. Why cooldowns of those lengths? 38. Why is the rule baseline "expert"? 39. Were the rule thresholds tuned? 40. Why mixed-population training is recommended? 41. What does Config A overfitting mean? 42. Why is your generalisation claim limited? 43. Why is the FER–RL loop not evaluated end-to-end? 44. How would FER noise affect the policy? 45. Why synthetic students (ethics + practicality)? 46. Why no human evaluation? 47. Why two model files in the repo? 48. Why bootstrap vs normal CI? 49. How do you know the policy didn't collapse? 50. What does the policy heatmap tell us beyond the action-effect table?

### 7.3 Fifty "difficult" examiner questions (attacks on validity)
1. Your headline RL results use simulated affect, not your FER — what have you actually shown about *emotion-aware* tutoring? 2. The DQN optimises the reward and is evaluated on (a transform of) the same reward — isn't the comparison tautological? 3. Δk_norm is both reward term and evaluation metric — quantify the circularity. 4. You tuned reward weights and emotion thresholds "to maximise cumulative reward on validation rollouts" — isn't every reported number then optimistically biased? 5. Cohen's d 1.8–3.3 across 10 near-deterministic seed means — does d here measure anything pedagogically meaningful? 6. The simulator's action-effect table encodes the pedagogy you claim the DQN "discovered" — how do you separate learning from baked-in structure? 7. Productive failure: your learner gains 10× more from wrong answers — can the policy farm reward by inducing failure? Show it can't. 8. If incorrect answers raise mastery, what stops `no_action` + hard problems from maximising Δk? 9. Your POMDP has hidden difficulty but the DQN has no belief state — prove the Markov assumption isn't violated on the observation. 10. The rule baseline's thresholds were frozen and "not tuned vs DQN" — did you give the heuristic a fair fight? 11. Engagement threshold 0.10 ⇒ recall 1.0 ⇒ trivial classifier — defend reporting engagement F1 0.975. 12. Remove engagement from Macro F1 — what's left? (≈ (0.358+0.224+0.255)/3 ≈ 0.28.) 13. Confusion (157) and frustration (80) positives — report confidence intervals; aren't these numbers noise? 14. No FER variance/CI is reported — is 0.453 vs 0.445 a real difference? 15. Best checkpoint at epoch 1 ⇒ did the SE/BiLSTM/attention learn anything? Show an ablation. 16. With batch size 4 and frozen-ish features, justify the temporal stack's existence. 17. DAiSEE subject identity leakage across splits — did you check person-disjoint splits? 18. Controlled "study-like" recording — what's your evidence of classroom ecological validity? 19. emotion_id is a deterministic function of f,c,b — it adds zero information; why include it? 20. Feeding a 4-class categorical as an ordinal scalar imposes false geometry — did you test one-hot? 21. Masking is applied at eval but only via uniform resampling at train — characterise the resulting train/eval policy gap. 22. The DQN never executes masked actions, so its Q-values for them are arbitrary — does softmax/ε eval ever leak them? 23. Linear reward scalarisation hides Pareto structure — show the trade-off frontier. 24. Why should w_k=0.35 dominate w_e=0.20 — what value judgment is that, and who authorised it pedagogically? 25. Reward is mostly positive (engagement always adds) — is the agent learning to teach or to keep students nominally "engaged"? 26. γ=0.99 with 50-step caps ⇒ effective horizon exceeds episode length — is the discounting even doing anything? 27. Your "generalisation" varies only personality coefficients, not the dynamics family — that's interpolation, not generalisation. Respond. 28. No sim-to-real: what is your evidence the policy survives real FER error rates (eng F1 0.975 but conf/frus F1 ~0.24)? 29. With confusion/frustration FER recall ~0.33, the RL state's affect channels are wrong ~2/3 of the time in deployment — what happens to the policy? 30. The action mask guarantees "safety" — but the mask is hand-coded; isn't safety then assumed, not learned? 31. You claim 7/7 coverage — the 7 dimensions are self-selected; construct a different axis set where you score lower. 32. Two papers (Sayed, Guo) are emotion-aware DQN ITS — your only true differentiator is "benchmarked FER" which you then don't connect to the RL — restate your contribution precisely. 33. The IRT parameters and λ persistence values are presented as theory-derived but are tunable defaults — which numbers are genuinely from cited empirical work vs chosen by you? 34. Henke's λ are from a specific population/instrument — is importing them into your simulator valid? 35. Pekrun's CVT is appraisal-based; you reduce it to thresholds on intensities — is that a faithful operationalisation? 36. Why is "success rate" defined with unstated thresholds k*, η*, E+? Give the numbers and justify them. 37. Convergence indicator uses a tolerance ε_c and window W never specified — report them. 38. The persistent-frustration dropout never fired in any episode — then is the dropout mechanism (and its penalty) doing anything, or is it inert? 39. If no episode ever dropped out, how is the safety/affect-regulation benefit demonstrated rather than asserted? 40. Mean reward ~2.0 over 50 steps with per-step reward clipped to [-1,1] — decompose how much is engagement vs learning gain. 41. Policy concentrates 77% on two actions — distinguish "interpretable specialisation" from "near-collapse." 42. You compare to "random over the legal mask" — but the mask already encodes good pedagogy, so even random is a strong baseline; does that deflate your DQN-vs-random gap's meaning? 43. Reproducibility depends on hard-coded Kaggle paths — can an examiner reproduce your FER numbers at all? 44. The 9,068 vs 8,571 (split sum) discrepancy — account for the missing ~497 clips. 45. Threshold tuning on val then frozen — but val Macro F1 (0.512) > test (0.453); did the thresholds overfit val? 46. Your abstract claims the system "responds to the learner as they are" — given USE_REAL_FER=False, is that claim supported by any experiment? 47. What is the marginal contribution of SE vs no-SE, attention vs last-timestep, T=24 vs T=16 — with numbers and CIs? 48. The smooth-L1/Huber loss and reward clipping both bound the target — are you double-stabilising and masking a value-scale problem? 49. If you retrained the rule-based tutor's thresholds with the same budget you spent tuning the DQN's reward, how confident are you it would still lose? 50. State the single sentence that is your defensible contribution, given the perception layer and decision layer were never run as one system on real data.

---

## 8. Weakness Analysis (consolidated)

**Construct / internal validity**
- **W1 (biggest).** No end-to-end evaluation: FER and RL never run together on real data (`USE_REAL_FER=False`). The thesis honestly states this, but the title/abstract promise more than the experiments deliver.
- **W2.** Circularity: the DQN is trained and evaluated in a hand-built simulator whose action-effect table and reward encode the target pedagogy; Δk_norm is both optimised and reported; reward weights/emotion thresholds were tuned to maximise the reported reward.
- **W3.** Productive-failure rule (incorrect gain ≫ correct gain) is counterintuitive and creates a potential reward-farming exploit; must be defended carefully.
- **W4.** POMDP claimed, memoryless DQN used; emotion_id redundant and mis-encoded as scalar.

**FER measurement**
- **W5.** Engagement head is effectively a majority classifier (threshold 0.10, recall 1.0); inflates Micro/Weighted/Samples F1.
- **W6.** Confusion/frustration barely detected (F1 ~0.22–0.26) on tiny positive counts; high variance, no CIs reported.
- **W7.** Best checkpoint at epoch 1 ⇒ little genuine training beyond ImageNet features; ablations of SE/attention/T not reported with variance.
- **W8.** Margin over ShuffleNet (0.453 vs 0.445) likely within noise; single-run FER numbers.

**External validity**
- **W9.** DAiSEE controlled conditions; possible subject leakage across splits; sim-only RL ⇒ no sim-to-real evidence; "generalisation" only over personality params.

**Statistical**
- **W10.** Cohen's d across 10 low-variance seed means inflates effect sizes; CI method inconsistent (normal vs bootstrap) between methodology and results.

**Engineering / reproducibility**
- **W11.** Hard-coded Kaggle paths; two divergent model files; stale config comment (10% vs 30%); split-count discrepancy (9,068 vs 8,571).

**Threats to validity to name proactively in the defense:** selection (which baselines, which 7 dimensions), construct (reward = both objective and metric), and ecological (simulation, controlled dataset). Naming them first disarms them.

---

## 9. Slide Preparation Guide

**Ch.1 Introduction**
- *On slides:* the gap (tutors track cognition, ignore affect; disengagement drives dropout); one-sentence contribution; the two-stage figure.
- *Not on slides:* long motivation prose, citation lists.
- *Key message:* "Affect as a control signal, validated in two layers."

**Ch.2 Background**
- *On slides:* one diagram each for CNN/transfer learning, MDP/DQN loop, Pekrun's 4 emotions, flow theory. Definitions as captions.
- *Not on slides:* full LSTM gate equations, derivations.
- *Key message:* "Standard, well-grounded building blocks — no exotic theory."

**Ch.3 Literature review**
- *On slides:* the 7-dimension coverage matrix (your strongest single slide) + the two clusters (deep-RL-no-affect vs affect-no-deep-RL).
- *Not on slides:* 14-row prose summaries.
- *Key message:* "Nobody unifies benchmarked perception + deep value-based affect-aware control."

**Ch.4 Methodology**
- *On slides:* system_overview figure; FER pipeline figure; MDP tuple; reward equation; hyperparameter provenance table (shows rigour). One slide per stage.
- *Not on slides:* every augmentation probability, every λ value — keep in backup slides for Q&A.
- *Key message:* "Theory-inherited environment; agent only learns to act."

**Ch.5 Results**
- *On slides:* multi-label Macro F1 bar (OURS highest); the "accuracy is misleading" SVM-vs-OURS per-label F1 figure; RL headline table; policy heatmap.
- *Not on slides:* extended reproduced-from-source comparison tables (backup only); raw per-seed dumps.
- *Key message:* "Macro F1 is the honest metric; the policy is the best on every outcome metric **in simulation**, and behaves interpretably."
- **Put the limitation slide here, not hidden at the end:** state W1 (no end-to-end) before they ask.

**Ch.6/7 Conclusion / Future work**
- *On slides:* contribution in one line; top 3 limitations; the obvious next step (close the loop on real data; add modalities for confusion/frustration).
- *Key message:* "Foundations + interface are in place; closing the loop is the next study."

**Backup slides (essential):** SE placement diagram; threshold-tuning grid; masking scheme (train vs eval); productive-failure rationale; Cohen's d definition; reward decomposition.

---

## 10. Knowledge Gaps — ranked priority (master these to 100%)

1. **Why the DQN's win is meaningful despite being in-simulator** (circularity rebuttal: structured multi-step credit assignment vs greedy heuristic; the simulator is theory-grounded and the baseline shares it). *If you nail one thing, nail this.*
2. **The productive-failure mastery rule** (GAIN_INCORRECT=1.0 vs CORRECT=0.1) and why it can't be reward-farmed (decay term, affect penalties, base_gain structure, clipping).
3. **Macro F1 vs the inflated metrics**, and the engagement-head degeneracy (threshold 0.10 → recall 1.0). Be first to admit it.
4. **POMDP vs memoryless DQN** — the partial-observability framing and the v7 persistence channel as hand-crafted memory.
5. **DQN masking: train (uniform resample) vs eval (−∞)** and the implications.
6. **Cohen's d / CI methodology** — what d actually measures across low-variance seeds; reconcile normal vs bootstrap CI.
7. **Reward design** — weight provenance, why scalarised, why clipped, engagement-positivity bias.
8. **Threshold tuning + 3-level imbalance handling** — why double-correction fails, why thresholds are the cheap win.
9. **DQN internals** — Bellman target, target network, replay, Huber loss, γ vs episode length.
10. **Transfer learning behaviour** — why epoch-1 peak, ImageNet-features-dominate argument, BN-at-batch-4.
11. **The model files** — know **exp38** (`model_exp38.py`) is canonical for the thesis numbers; exp39 is the MTCNN variant; bare `model.py` is legacy. Be able to recite exp38's forward pass: `[B,T,3,224,224]` → reshape `[B·T,…]` → ResNet-50 → `[B,T,2048]` → SEBlock1D gating → 2-layer BiLSTM → `[B,T,512]` → additive temporal attention → `[B,512]` → MLP → 4 logits.
12. **AR(1) affect + flow + Pekrun + Hake provenance** — which constants are cited-empirical vs your tuning.
13. **DAiSEE specifics** — split sizes, prevalence per label, subject-leakage question, 9,068 vs split-sum.
14. **The 7-dimension matrix** — be ready for "your axes are gerrymandered."
15. **Sim-to-real / deployment envelope** — how FER error (conf/frus recall ~0.33) propagates into the policy; the action mask as the safety backstop.

---

### Appendix: confirmed numbers to memorise
*(All re-verified 2026-06-12 against the source files named below.)*
- **FER** (`exp38_.../checkpoints/.../test_report.json`): Macro 0.453 / Micro 0.724 / Weighted 0.798 / Samples 0.746. Per-label F1: eng 0.975, bor 0.358, frus 0.255, conf 0.224. Per-label acc: eng 0.951, conf 0.802, frus 0.911, bor 0.462. Test support per positive class: eng 1696, bor 377, conf 157, frus 80 (of test set). Thresholds 0.30/0.10/0.60/0.60. Val Macro F1 peak 0.5117 @ **epoch 1**. Splits 5,358/1,429/1,784.
- **RL Config B (mixed)** (`RL_Module/figures/final_thesis_algorithm_comparison/`): DQN gain **0.5484** / reward 2.031 / success 0.295 / adapt-acc 0.644; Rule 0.4598/1.938/0.156/0.379; Random 0.4144/1.399/0.101/0.288. **DQN vs Rule d=2.009, p_Holm=5.1e-3**; DQN vs Random d=3.054, p_Holm=6.2e-4. Config A (canonical) DQN gain 0.6023, CoV 0.1127; Config B CoV 0.1119. Canonical→mixed transfer gap +0.049. Dropout rate 0.000 across all. 10 seeds, 10,000 students, 50k steps, 1,000 eval episodes, 50 steps/episode.
  - **⚠ Sharpen the Cohen's d point with this:** the baselines are *near-deterministic* — Rule learning-gain std ≈ 0.005–0.011, Random std ≈ 0.005–0.009, vs DQN std ≈ 0.06. The pooled SD that d divides by is dominated by the baselines' near-zero variance, so d 2–3 largely reflects how *tight* the deterministic baselines are, not a large pedagogical separation (the raw gain gap is only ~0.09–0.13). Say this before the examiner does (W10).
  - **Note:** the A-vs-B population study and the algorithm comparison both use seed set `[7,13,21,42,99,314,555,777,888,999]`, which differs from `config.py SEEDS` `[42,0,1,7,13,21,99,100,200,314]`. Harmless (different scripts, fixed sets) but be ready to explain if asked about reproducibility.
- **Policy:** scaffold 31.7%, harder 45.6%; scaffold on 90% confused, harder on 99% bored, encouragement on 74% frustrated.
