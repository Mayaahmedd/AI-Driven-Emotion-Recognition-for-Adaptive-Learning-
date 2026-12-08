9 December 2026

The Editor
*Discover Artificial Intelligence*
Springer Nature

Dear Editor,

We are pleased to submit our manuscript, **"AI-Driven Emotion Recognition for Adaptive Learning: A Closed-Loop Facial Expression Recognition and Deep Q-Network Tutoring Framework"**, for consideration as a **Research** article in *Discover Artificial Intelligence*, within the collection **"Reimagining Education, Training, and Workforce Development with Artificial Intelligence"**.

**Context.** Online learning environments rarely perceive or respond to a learner's emotional state. Research on facial expression recognition (FER) for education mostly stops at classification, while reinforcement-learning tutors that adapt to affect typically rely on hand-labelled emotion inputs or multi-sensor rigs. The two lines of work have seldom been joined.

**What the manuscript contributes.**
1. A multi-label FER model for four academic affective states (boredom, engagement, confusion, frustration), trained on the public DAiSEE benchmark. We compare it with six alternative architectures that were all retrained under one standardised preprocessing and evaluation pipeline, so the comparison is controlled rather than collected from papers with different protocols.
2. A fully specified Markov decision process for affect-aware tutoring. All transition, reward and action parameters are reported in the paper, and a deep Q-network policy is evaluated against a rule-based expert and a random policy over ten seeds, with effect sizes and Holm-corrected tests.
3. An adapter interface that lets the same policy consume either simulated or webcam-derived affect without retraining.

We report the limitations plainly. The reinforcement-learning results are obtained in simulation. Under the label mapping used, the engagement output of the FER model is not discriminative, and we report threshold-free ROC-AUC values for every label. All code is publicly available so the results can be reproduced.

**Fit with the journal and the collection.** The work combines computer vision, reinforcement learning and AI in education, and it emphasises reproducible evaluation, which matches the journal's interest in applied and methodological AI research. It falls directly under the collection's topic *"intelligent tutoring and adaptive systems for lifelong learning and upskilling"*: the system adapts tutoring decisions to a learner's affective and cognitive state, and the paper reports openly what this approach can and cannot yet do before classroom deployment. The work also relates to the collection's focus on SDG 4 (quality education).

**Declarations.** This manuscript is derived from the first author's bachelor thesis at the German University in Cairo (2026). The thesis has not been published as a journal or conference article, and this manuscript has not been published and is not under consideration elsewhere. All authors have approved the submission. The work received no specific funding, and the authors declare no competing interests. No new human-subject data were collected; facial data come from the public DAiSEE dataset, used under its licence. An AI writing assistant was used to help draft and edit the text, as stated in the manuscript; the authors verified all content and take full responsibility for it.

Thank you for considering our manuscript.

Yours sincerely,

Maya Ahmed Abdelhafez Ali (corresponding author)
Faculty of Media Engineering and Technology, German University in Cairo, Cairo, Egypt
maya.abdelhafez@student.guc.edu.eg

on behalf of all authors (Maya Ahmed Abdelhafez Ali, Aya Salama Abdelhady)
