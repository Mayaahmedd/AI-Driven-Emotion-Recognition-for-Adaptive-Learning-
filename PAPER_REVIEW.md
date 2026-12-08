# Pre-submission review — "AI-Driven Emotion Recognition for Adaptive Learning" (Discover Artificial Intelligence)

Reviewed: `Article_Title.zip` (sn-article.tex + figures), `Article_Title.pdf`, the Springer Nature LaTeX user manual, the Discover AI submission guidelines, the Nature Portfolio "how to write" page, and the code/results in this repo.
Date of review: 7 Dec 2026.

Severity: **[BLOCKER]** must fix before submitting · **[MAJOR]** a reviewer will very likely flag it · **[MINOR]** polish.

---

## 1. Journal choice

- Discover Artificial Intelligence is an active, fully open-access Springer journal. It accepts the "Research" article type and is indexed in Scopus/DOAJ/Ei Compendex (CiteScore 6.2, SJR Q1). It has **no Clarivate Impact Factor** (it is not in Web of Science Core Collection). If your faculty only counts IF journals, take that into account.
- APC: your page showed the EKB/STDF "Explore open access funding" link. The STDF & EKB agreement with Springer Nature runs to 2029. Click that link in Snapp to confirm that GUC is eligible and how much of the APC is covered. Coverage depends on the institution, and the corresponding author must have an Egyptian affiliation (yours does).
- Fit: the scope matches. Because the RL results are simulation-only and the FER results are modest, a broad AI venue like this is a realistic target.
- More specialised alternatives, if you prefer them: *Smart Learning Environments* (Springer OA), *Education and Information Technologies* (Springer), *IEEE Transactions on Learning Technologies*, and *International Journal of AI in Education*. These are stricter about evaluation with real students, so I would stay with Discover AI unless you add a user study.

## 2. Springer LaTeX user-manual compliance

| Rule (manual) | Status |
|---|---|
| Use sn-jnl.cls, no extra packages/custom fonts | OK, the package list is the stock one |
| Figures at the same level as .tex, no subfolders, no subfigures | OK |
| Max three heading levels | OK (section/subsection/subsubsection) |
| `\bmhead` for back-matter heads | OK |
| Table footnotes via `\footnotetext` | OK |
| `referee` (double spacing) for peer review; `lineno` recommended | **Missing.** Use `\documentclass[referee,lineno,pdflatex,sn-vancouver-num]{sn-jnl}` |
| BibTeX preferred | You use an inline `thebibliography`. That is allowed but it is why reference details are incomplete. Either way works. |
| "Avoid fine-tuning commands" | OK |

**Clean the ZIP [MINOR]:** remove `user-manual.pdf`, `empty.eps`, `fig.eps`, the template `sn-bibliography.bib` (it only holds the sample entries) and the unused `.bst` files. Keep only `sn-vancouver-num.bst`. Rename the figures to `Fig1.png` … `Fig8.png` as the guidelines ask.

**Remove internal comments in the .tex [MAJOR]:** reviewers receive the source. Delete these:
- `%% Show this paragraph to Dr. Aya and adjust if she reads her role differently.` (line 693)
- `STDF/EKB rule ...` comment (lines 59–62) and the `FONTS:` comment (lines 37–40)

## 3. Discover AI / Nature-Portfolio guideline compliance

| Requirement | Status |
|---|---|
| Abstract < 250 words | OK (~230) |
| Cover letter | **To do.** Required in Snapp |
| Funding statement | OK |
| Competing interests | OK |
| Ethics statement | OK. It also needs a sentence saying that you obtained DAiSEE under its licence/EULA and that no images from it are reproduced |
| Data availability | OK |
| Code availability | **Problem, see §5** |
| Author contributions | OK |
| Numbered citations `[1]` | OK |
| DOIs as full links for every reference | **Missing for most refs**, and many refs have no volume or pages |
| Figure captions start with "Fig." and have no final period | OK |
| Figure resolution (line/combination art ≥ 600 dpi) | **Fail.** Fig4 ≈ 180 ppi, Fig6–8 ≈ 200–250 ppi at full width, Fig1–3 ≈ 350–400 ppi. Re-export the charts as vector PDF/EPS, or as PNG at 600 dpi |
| Colour-blind safe (patterns, not only colour) | Check Fig4, Fig6, Fig7 and Fig8 |
| Abbreviations defined once and used consistently | Mostly OK. "bal. CSV" and "OS-CSV" are file-format jargon, so rename them (e.g. "class-balanced index", "fixed-multiplier oversampling") |
| **AI-use disclosure** (Springer Nature policy) | **[BLOCKER] Missing.** Springer Nature requires LLM use beyond copy-editing to be documented in the Methods (or Acknowledgements). Since Claude generated the text, add a declaration, e.g.: *"Claude (Anthropic) was used to assist in drafting and editing the manuscript text. The authors reviewed and verified all content, results and references and take full responsibility for the work."* An LLM can't be listed as an author. |

## 4. Problems in the paper text

### 4.1 References — [BLOCKER]
Several references look invented or misattributed, which is typical of LLM-drafted bibliographies. A single fake reference can get a paper desk-rejected or retracted. **Check every one of the 49 entries against Google Scholar/Crossref and add DOIs.** These are confirmed or suspected:

| Ref | Problem |
|---|---|
| [30] Henke, Becker, Schmidt, *IEEE TAC* 2026 | No such paper found. A 2025 paper by A. Henke et al. on affective dynamics with DSEM in an ITS exists, with different co-authors and venue. Find the real one and check that it gives λ = 0.69/0.60/0.47/0.36 |
| [32] Sudharsan, Iyer, Park, *CEAI* 2026 | Not found. Probably fabricated. The "intervention catalogue" claim depends on it |
| [28] Wang F., *IJAIED* 2018 | The real paper is Wang Y., Ren F., Quan C., "A new factored POMDP model framework for affective tutoring systems", *IEEJ Trans. Electr. Electron. Eng.* 13(11), 2018, doi:10.1002/tee.22725 |
| [19] Mehta et al., *IEEE Access* 2022 | The real paper is Mehta N.K., Prasad S.S., Saurav S., Saini R., Singh S., *Applied Intelligence* 52, 2022 |
| [38] RLTutor | The real authors are Kubotani Y., Fukuhara Y., Morishima S. (arXiv:2112.00190) |
| [9] Abedi & Khan | Published at CRV 2021 (Conf. on Robots and Vision), not WACV. Fix the venue and pages |
| [39] Sanz Ausin, Mavrikis, Gutierrez-Santos | Wrong author combination. Sanz Ausín works with M. Chi (NC State). Verify |
| [6], [7], [11], [15], [17], [18], [20], [21], [37], [40], [41] | No volume, pages or DOI, and I couldn't confirm them. Verify each one. [18]'s title/authors look mixed up with Vistorte et al., *Front. Psychol.* 2024 |
| [10] Gupta et al. (DAiSEE) | Real, but Table 1 is wrong about it: see 4.2 |

Also, `ref36` does not exist in the list (the numbering jumps from 35 to 37). That is harmless with natbib, but it is a sign the list was assembled by hand.

### 4.2 Factual and internal inconsistencies — [MAJOR]
1. **DAiSEE counts:** the paper says 9,068 clips, but the splits add up to 5,358 + 1,429 + 1,784 = **8,571**. Explain the difference (unlabelled or removed clips).
2. **Table 1, Gupta et al.:** the text says InceptionNet/C3D/LRCN, but the table says "C3D / I3D, 3D CNN". 57.9% is LRCN's **engagement** accuracy, not the mean of the four states. The footnote is wrong.
3. **Figure 2 vs. the method text:** the figure shows "Face detection · Landmarks" and a "1×1024" attention output. The text says there is no face detection (whole frame resized) and the output is 512-dim. Fig 3 also says "face-aligned window". Make them consistent. Note that face cropping (MTCNN) is exp39, not the reported exp38 model.
4. **"95% bootstrap confidence intervals":** the code computes mean ± 1.96·SE (`evaluation/metrics.py:33`). That is a normal-approximation CI, not a bootstrap one. Either change the wording or compute a real bootstrap or t-based CI (with n = 10, t = 2.262 is more correct than 1.96).
5. **Statistical test not named:** the p-values come from **Welch's t-test** with Holm correction over a family of 12 tests (2 configs × 2 baselines × 3 metrics). Say so. Note also that the Holm code does not enforce monotonicity (e.g. Config A success p_holm 0.0028 < an earlier adjusted p). The conclusions don't change, but fix the code.
6. **Evaluation episodes:** the paper says 1,000 per seed. The report JSONs say **500**.
7. **Observation includes ι (6-D):** check this against the run that produced the tables (`obs_ablation="full_emotion"` → 6-D, OK). However, `FINAL_DQN_MODEL_REPORT.md` selected a model **without** emotion_id and with 20 seeds. Make sure the paper describes the model that produced Tables 5–6 (the `final_thesis_algorithm_comparison` run).
8. **Leftover draft text in the paper:**
   - Table 4 footnote a: "...recovered as the unique integer solution ... Please confirm against the evaluation log before submission." I confirmed it from `test_predictions.csv`: boredom positives = 377, TP 267, FP 849, TN 558. Replace the footnote with plain counts and delete footnote a.
   - Table 7 footnote: "computed ... by applying the scoring rule used in ... the first author's thesis, which was recovered by reproducing that table's own published totals". Delete it. Just state the scoring rule.
   - "Stating this plainly is not a concession but the argument of the paper", "These limitations locate the results rather than undermine them": rhetorical, LLM-style phrasing. Tone it down.
   - "Only three groups of values were set: …" lists two groups.
9. **Overclaims:** "the first cross-architecture comparison", "the first valid ... comparison", "the first unified standardised multi-label protocol". Soften to "to our knowledge". The conclusion also says early stopping at epoch 1 "demonstrates that ImageNet pretraining already captures the dominant visual representation". It does not demonstrate that; it is equally consistent with the model barely learning. Rephrase.
10. **Rule A thresholds "calibrated ... to maximise cumulative reward"** makes the labelling depend on the reward, which is circular. Either justify it or say the thresholds were fixed a priori.
11. **Rule B uses a 0.5 confidence threshold**, but the FER uses tuned per-label thresholds (0.10–0.60). Explain why the deployed adapter ignores them.
12. **Ablation table (Table 6)** mixes architectures (one row is ShuffleNet, and the wBCE row is the T = 16, 1-layer model). It is not a controlled ablation of the proposed model. Either rename it to "imbalance-handling comparison" or run the ablation on the proposed architecture (exp40 seems to be that; use its results).
13. Values the paper hides in "the public code repository" (k*, η*, E⁺, cooldown, g_base(a), τ_x(a)) belong in a table or appendix. Reviewers won't go and look them up. Note that g_base is 0 for encouragement/break/no-action.

### 4.3 Scientific weaknesses reviewers will raise — [MAJOR]
- **The engagement head is degenerate.** Recomputed from `test_predictions.csv`: TN = 0, and the minimum engagement probability on the test set is 0.71, so it predicts "engaged" for every clip whatever the threshold. You already admit this, which is good, but also report **ROC-AUC per label**. Recomputed AUCs are engagement 0.669, boredom 0.570, confusion 0.611, frustration 0.634. These are close to chance. Saying so honestly is better than having a reviewer find it, and AUC is threshold-free.
- **The best validation epoch is epoch 1 in every run**, and the engagement threshold sits at the lower edge of the grid (0.10). Both suggest under-training. Consider more epochs, a higher LR for the head, or a frozen-backbone warm-up, then re-report.
- **The RL evidence is simulation-only** and the simulator was designed by the authors. The 0.088 gain over a hand-written heuristic in your own simulator is weak external evidence. Add a sensitivity analysis over simulator parameters (λ, β, noise). There seems to be existing code for this (`sensitivity_analysis`); use it.
- **The FER and DQN are never connected in an experiment.** At minimum, run the trained policy with its affect input replaced by FER outputs on DAiSEE test clips, or with simulated noise matching the FER confusion matrices. That would make the "closed loop" claim real.

## 5. Problems in the implementation — fix before claiming reproducibility

1. **[BLOCKER] Table 3 hyperparameters are wrong.** The paper says every DQN hyperparameter is an SB3 default and "no learner hyperparameter was overridden". The code and result JSONs actually used:

   | | Paper (SB3 default) | Actual run (`config.py`, report JSON) |
   |---|---|---|
   | learning rate | 1e-4 | **5e-4** |
   | batch size | 32 | **64** |
   | replay buffer | 1,000,000 | **100,000** |
   | target update | 10,000 | **2,000** |
   | exploration fraction | 0.1 | **0.3** |

   There is also a `dqn_hyperparameter_study`, so the claim that the result "cannot be attributed to hyperparameter search" is false. Rewrite Table 3 with the real values and say they were selected by a grid study. This kind of mismatch can lead to retraction if it is found later.
2. **[MAJOR] Action-masking bug in training** (`RL_Module/environment/student_env.py`, `DQNSafeEnv.step`). When the agent picks a masked action, the wrapper silently runs a different random allowed action. SB3 still stores the **originally chosen** action in the replay buffer, so the Q-update credits the wrong action. It also replaces *greedy* invalid choices, not only exploratory ones as the paper says, and the TD target's max over a' is not masked. Fix this with a DQN subclass that applies the mask inside action selection (and ideally in the target). Alternatively, describe the current behaviour accurately in the paper. Retraining after the fix may change the numbers.
3. **[MINOR]** `DQNSafeEnv` uses a fixed RNG seed (`DEFAULT_SEED`) for every run, which contradicts "all stochastic components derive from the seed index".
4. **[MAJOR] Checkpoint selection:** the best checkpoint is chosen by validation learning gain, and the selected-eval scores are almost identical to the validation scores. Confirm that validation and final evaluation use **different** learner/episode seeds. Otherwise the reported numbers are biased upward.
5. **[MINOR] FER pos_weight** is computed from the *oversampled* training CSV (`compute_pos_weight(TRAIN_CSV)`). That is a milder version of the "double correction" the paper warns against. Either compute it on the original split or describe it as is.
6. **[BLOCKER for Code Availability] The public GitHub repo:**
   - The code for the reported FER model (**exp38**) is **not in the repo**. Only exp39–41 are tracked, and `RESULTS/` is git-ignored. Add exp38 code and its result files (test predictions, train_log).
   - **110 PDFs of other authors' papers** are committed publicly (e.g. Pekrun 2006, the `0x_*_Papers/` folders). That is redistribution of copyrighted material. Remove them from the repo and its history.
   - A whole virtualenv (`.venv311/`, ~1,100 files), `RL_Module copy/`, thesis drafts and slides are committed. Clean up, add a README that shows how to reproduce each table, and archive a release on Zenodo to get a DOI for the Code Availability statement.

## 6. Suggested order of work
1. Verify and fix all references (with DOIs) and add the AI-use declaration.
2. Correct Table 3 and the other factual inconsistencies in §4.2; delete the leftover notes and comments.
3. Fix the masking bug; re-run the 10-seed comparison (≈ few hours on CPU) and update Tables 5–6 and the figures.
4. Add per-label AUC and the parameter tables; regenerate figures at 600 dpi.
5. Clean the GitHub repo (add exp38, remove PDFs/venv), tag a release, and get a Zenodo DOI.
6. Write the cover letter, switch on `referee,lineno`, clean the ZIP, and get Dr. Aya's sign-off before submitting.
