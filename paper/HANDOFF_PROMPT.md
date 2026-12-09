# Handoff prompt: continue preparing the paper and repository

Paste everything below into a new Claude Code session opened in the repository folder
`~/Documents/GitHub/AI-Driven-Emotion-Recognition-for-Adaptive-Learning-`.

---

You are continuing work on a research paper and its code repository. Read this whole brief before doing anything. Then confirm the current state yourself (git log, files, a compile) before making changes.

## 1. The project

- **Paper:** "AI-Driven Emotion Recognition for Adaptive Learning: A Closed-Loop Facial Expression Recognition and Deep Q-Network Tutoring Framework".
- **Authors:** Maya Ahmed Abdelhafez Ali (first and corresponding author, a student) and Dr. Aya Salama Abdelhady (supervisor). Both are at the Faculty of Media Engineering and Technology, German University in Cairo (GUC), Egypt. The paper comes from Maya's bachelor thesis.
- **Target journal:** *Discover Artificial Intelligence* (Springer, open access, Scopus Q1, no Impact Factor). Article type: **Research**.
- **Planned collection:** "Reimagining Education, Training, and Workforce Development with Artificial Intelligence" (deadline **25 December 2026**, https://link.springer.com/collections/cihhdgcfbh). Backup collection: "Embodied AI for Human-Aware Interaction" (deadline 10 April 2027). The "Transforming Education through AI" collection is closed.
- **Publication fee:** likely covered by the Egyptian Knowledge Bank (EKB/STDF) agreement, which is confirmed only after acceptance. The first and corresponding authors must have Egyptian affiliations only.
- **What the work contains:**
  1. A multi-label FER model (ResNet-50, Squeeze-and-Excitation block, 2-layer BiLSTM, temporal attention) trained on DAiSEE for boredom, engagement, confusion and frustration. Macro F1 is 0.453, the best of 7 configurations retrained under one shared pipeline.
  2. A tutoring Markov decision process (MDP) with a DQN policy (Stable-Baselines3) over 8 teaching actions with a safety mask, trained on 10,000 simulated learners over 10 seeds. Configuration B learning gain is 0.533, against 0.460 for a rule-based tutor and 0.414 for random actions.
  3. A FERAdapter between the FER model and the policy. Its real-FER mode only passes the top emotion label; the full live webcam loop is **not** implemented, and the paper says so.

## 2. Where everything is

- **Repository:** `~/Documents/GitHub/AI-Driven-Emotion-Recognition-for-Adaptive-Learning-`, remote `https://github.com/Mayaahmedd/AI-Driven-Emotion-Recognition-for-Adaptive-Learning-` (public).
- **Working branch:** `cleanup-for-publication`. It holds all the work below, about 21 commits ahead of `main`. **It is NOT pushed yet.**
- **`main` on GitHub:** was history-rewritten and force-pushed, so it no longer contains third-party PDFs, the virtualenv or old copies. It does **not** contain any of the paper or code fixes. A full backup of the old history is at `~/Documents/GitHub/AI-Driven-Emotion-Recognition-backup-before-history-purge-2026-12-07.git`.
- **Paper source:** `paper/src/sn-article.tex`, plus `sn-jnl.cls`, `sn-vancouver-num.bst` and `Fig1`–`Fig7` (each as `.pdf` and `.png`).
  - This uses the official Springer Nature LaTeX template. Do not add packages or fonts, and keep the references embedded in `thebibliography`.
  - The document class is `\documentclass[lineno,pdflatex,sn-vancouver-num]{sn-jnl}`: single spacing with line numbers, as Maya chose. Double spacing (`referee`) is not required by this journal.
- **Submission package:** `paper/submission.zip`, which holds exactly the tex, cls, bst and figure files. Rebuild it after any paper change:
  `cd paper && rm -f submission.zip && zip -q -j submission.zip src/sn-article.tex src/sn-jnl.cls src/sn-vancouver-num.bst src/Fig*.pdf src/Fig*.png`
- **Compiled preview:** `paper/preview.pdf`, currently 31 pages.
- **Cover letter:** `paper/cover_letter.md` and `paper/cover_letter.pdf`. The PDF is Arial 12 pt, rendered from the Markdown with headless Chrome. It names the collection and discloses the thesis origin. Its date is 9 December 2026; update it if needed.
- **Figure scripts:**
  - `paper/figures_src/make_diagrams.py` draws Fig1–3, drawn at the 5.1 in print width, Arial 8–9.5 pt.
  - `paper/figures_src/make_charts.py` draws Fig4–7. Its function `fig5` writes `Fig4`, and so on, because the old per-label bar chart was removed. The function `fig4` writes `unused_per_label_bars`.
  - All figures are included at natural size with no `width=` option, so the printed text stays 8–11 pt.
- **Compiling locally:** `tectonic` is installed (Homebrew). Copy `paper/src/*` to a temporary folder and run `tectonic -X compile sn-article.tex`. The current state compiles with no errors and no undefined references.
- **Old original version** (for comparison only): `paper/original/Article_Title.zip` and `.pdf`. These are git-ignored.
- **Literature PDFs** (other authors' papers) are in `literature/`, which is git-ignored and must never be committed.

### Code and results
- **Reported FER model:** `FER_Module/exp38_multilabel_resnet_se_bilstm2_attention_24frames/` (code plus `results/`). The weights `best_model.pt` (117 MB) are local only, under `RESULTS/…` (git-ignored); upload them to a GitHub Release or Zenodo, not to git.
- **Engagement retrain:** `FER_Module/exp42_engagement_level3/`, with engagement positive only at level 3. It ran on Kaggle; the results are in `results/` (engagement AUC 0.594, F1 0.618, slightly below a constant classifier). The Kaggle notebook is in `kaggle_kernel/`.
- **RL module:** `RL_Module/`.
  - **Masking bug fix:** `agents/dqn_agent.py::MaskedDQN` applies the mask at selection time, so the replay buffer stores the action that was executed.
  - **Validation seeds:** use `config.VAL_SEED_OFFSET`, so they are disjoint from the evaluation seeds.
  - **Holm correction:** fixed in `evaluation/metrics.py::holm_adjust`.
  - **Reported results** come from `final_thesis_comparison.py` and `final_thesis_algorithm_comparison.py` (outputs in `final_thesis_comparison/` and `figures/final_thesis_algorithm_comparison/`). The pre-fix results are kept in the `*_pre_maskfix` folders.
- **Emotions-hidden comparison (not in the paper, by Maya's decision):** `RL_Module/emotion_observation_ablation.py`, results in `figures/emotion_observation_ablation/`. Hiding the emotions from the policy gave learning gain 0.574 vs 0.533 with emotions visible (not significant, Holm p = 0.31), and mean reward 2.079 vs 2.287.
- **Python environment:** use the project `.venv` (Python 3.9, SB3 2.7.1). The Kaggle CLI is installed with `uv tool` on Python 3.12 (`~/.local/bin/kaggle`).
- **Kaggle:** the private dataset `mayaahmedd59/daisee-frames-private` holds the DAiSEE frames and labels. The old public dataset was deleted. Never upload DAiSEE publicly; its licence forbids redistribution.

## 3. Decisions Maya has made. Respect them.

1. **Do not cut, compress or remove any content without asking Maya first.** Paraphrasing into simpler language is fine only when she asks for it, and must keep every number, citation, equation and table. She was upset once when content was trimmed without approval.
2. **Writing style:** simple, short, direct sentences in the active voice ("we trained…"). Passive is fine where it describes the system or data. No long dashes, and no AI-sounding phrases.
3. **Keep:**
   - the objectives list in the Introduction (the research-question list was removed at her request)
   - the numbers in the Conclusion
   - both Fig 1 and Fig 3
   - the three settings tables in the main text (no Supplementary Information file)
4. **DQN settings (Table 4):** show the real values the run used: learning rate 5×10⁻⁴, batch 64, buffer 100,000, target update 2,000, exploration fraction 30%, labelled "Tuned". Do **not** label them as SB3 defaults; Maya confirmed this.
5. **Name format:** `\fnm{Maya Ahmed Abdelhafez} \sur{Ali}` (indexed as "Ali, M."). Dr. Aya's line is unchanged (`\fnm{Aya} \sur{Salama Abdelhady}`); ask what she prefers. Never put "Dr" in the byline.
6. **Emotions-hidden comparison:** Maya chose **not** to add it to the paper, to keep the paper's objective that emotions matter. The Conclusion was reworded neutrally: "a learned policy acting on the learner's cognitive and emotional state beats fixed emotion-to-action rules". Do not add claims that seeing emotions *increases* learning gain. If a reviewer asks, the honest answer is: in simulation, hiding emotions did not reduce learning gain but changed the teaching style toward more encouragement and simplification.
7. **Declarations:** keep the Funding wording exactly ("This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."), and keep Competing interests, Use of AI tools and Author contributions unchanged unless Maya asks.
8. **Main FER result:** exp38 stays the main model. exp42 appears only as a robustness check in Section 5.3.

## 4. What has already been verified and fixed (do not redo)

- **References:** all 49 entries checked against Crossref and the original PDFs. Fake or garbled entries were replaced by the real papers (Henke 2026 Learn Instr; Wang, Ren and Quan 2018 IEEJ; Sudharsan 2026 Adv Eng Res; Guzman and Cruz-Mercado 2025 Qubahan Techno J; and others). DOIs are wrapped in `\url{}`. Gymnasium is cited as its NeurIPS 2025 version. Five preprints remain ([10] DAiSEE, [23] Malekshahi, [38] RLTutor, [41] Zerkouk, [47] Colas); they're acceptable but an editor may ask.
- **Table 11 (coverage) rows:** checked against the source papers and corrected.
- **Numbers:** all FER numbers recomputed from `test_predictions.csv`. All RL numbers are from the post-fix rerun:
  - A: DQN 0.620, rule 0.491, random 0.443
  - B: DQN 0.533, rule 0.460, random 0.414
  - Cohen's d: 3.86, 5.30, 1.57, 2.56
  - Holm-corrected p (Welch's t-test, family of 12 tests): 9.5e-5, 9.0e-6, 0.012, 1.2e-3
- **Journal-guideline checks passed:**
  - abstract under 250 words (currently about 246, so keep it under 250 if edited)
  - at most three heading levels
  - numbered citations; tables and figures cited in order; figure captions with no full stop at the end and no titles inside figures
  - figure lettering Arial 8–12 pt; vector figures with embedded fonts; colour-blind patterns
  - all declarations present, including the AI-use statement
- **Repository cleanup on the branch:** third-party PDFs and the venv are no longer tracked; `.gitignore` is updated; the README is rewritten for reproduction.

## 5. Still open (ask Maya before acting on anything outward-facing)

1. **Push to GitHub:** push the branch `cleanup-for-publication` and open a pull request into `main`. The paper's Code availability link points to this repository, so the fixes must be on GitHub before submission. **Ask before pushing.**
2. **Weights:** upload `best_model.pt` (exp38) to a GitHub Release or Zenodo, and optionally get a Zenodo DOI for the code.
3. **Dr. Aya:** she must read and approve the final PDF and cover letter, confirm her contribution sentence, her name format and the corresponding author. The cover letter says "All authors have approved the submission", which is only true after she says yes.
4. **Overleaf:** Maya should compile `paper/submission.zip` there once, as a final check.
5. **Submit in Snapp:**
   - article type Research
   - upload `submission.zip` and `cover_letter.pdf`
   - pick the collection on the Details tab
   - add Dr. Aya as co-author
   - answer the declaration questions to match the paper
6. **Optional live webcam demo:** a separate task. The files `FER_Module/src/inference/infer_webcam.py` and `infer_image.py` are empty. The FERAdapter would need to map all four FER scores onto the observation. A brief for this was proposed in the previous session.
7. **Security:** Maya pasted Kaggle API tokens in chat. She should expire them on kaggle.com and create a new one if Kaggle access is needed again. Never ask her to paste a token into chat; she saves it herself to `~/.kaggle/access_token`.

## 6. How to work with Maya

- Before answering several questions, restate each question, then answer it, so she doesn't get confused.
- Keep answers short and simple; she prefers concise replies.
- Show before and after for any change and get her approval for anything that removes content, changes results or claims, or touches GitHub, Kaggle or the journal.
- After any paper edit:
  - check that every number, citation, label, equation and table body is preserved (diff against a backup)
  - compile with tectonic
  - check that tables and figures are still cited in order
  - rebuild `submission.zip` and `preview.pdf`
  - commit on the branch with a clear message
- **Back up `sn-article.tex` before scripted edits.** A greedy regex once almost deleted most of the paper. When replacing a caption, anchor on the specific `\label{…}` and search backwards for its own `\caption{`.
