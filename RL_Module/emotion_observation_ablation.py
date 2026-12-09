"""Does the DQN policy use the learner's emotions?

Re-runs the reported Configuration B training and evaluation exactly
(same seeds, hyperparameters, reward, simulator, checkpoint selection and
500 evaluation episodes), with one change: the policy's observation hides
the four emotion intensities and the emotion identifier (obs_ablation
"knowledge_only"; those entries are set to zero). The simulated learner's
emotions still evolve, still enter the reward and still drive the safety
mask; only the policy cannot see them.

The result is compared with the reported full-observation run
(final_thesis_comparison/final_comparison_results.csv, Configuration B)
using Welch's t-test, Cohen's d and a Holm correction over three metrics.

Run from the repository root:
    .venv/bin/python -m RL_Module.emotion_observation_ablation
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import RL_Module.config as cfg
import RL_Module.final_thesis_comparison as ftc
from RL_Module.evaluation.metrics import holm_adjust

ABLATION = "knowledge_only"
CONFIG = "B_realistic_mixed"
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "emotion_observation_ablation"
OUT.mkdir(parents=True, exist_ok=True)

# keep models and monitor logs away from the reported run
cfg.MODELS_DIR = HERE / "models" / "emotion_observation_ablation"
cfg.LOGS_DIR = HERE / "logs" / "emotion_observation_ablation"
cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)

# force the hidden-emotion observation everywhere the comparison script builds an env
_StudentEnv = ftc.StudentEnv
_make_env = ftc.make_env


def _env(*args, **kwargs):
    kwargs["obs_ablation"] = ABLATION
    return _StudentEnv(*args, **kwargs)


def _menv(*args, **kwargs):
    kwargs["obs_ablation"] = ABLATION
    return _make_env(*args, **kwargs)


ftc.StudentEnv = _env
ftc.make_env = _menv


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0


def main() -> None:
    rows = []
    for seed in ftc.SEEDS:
        row, _ = ftc.run_single(CONFIG, seed)
        row["obs_ablation"] = ABLATION
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "hidden_emotion_results.csv", index=False)

    hidden = pd.DataFrame(rows)
    full = pd.read_csv(HERE / "final_thesis_comparison" / "final_comparison_results.csv")
    full = full[full["configuration"] == CONFIG]
    assert sorted(full["seed"]) == sorted(hidden["seed"]), "seed sets differ"

    tests = []
    for m in ("learning_gain", "success_rate", "mean_episode_reward"):
        a, b = full[m].astype(float).values, hidden[m].astype(float).values
        t, p = stats.ttest_ind(a, b, equal_var=False)
        tests.append({"metric": m, "emotions_visible_mean": round(a.mean(), 4),
                      "emotions_hidden_mean": round(b.mean(), 4),
                      "difference": round(a.mean() - b.mean(), 4),
                      "visible_std": round(a.std(ddof=1), 4), "hidden_std": round(b.std(ddof=1), 4),
                      "cohens_d": round(cohens_d(a, b), 3), "t": round(float(t), 3), "p_raw": float(p)})
    for r, ph in zip(tests, holm_adjust([r["p_raw"] for r in tests])):
        r["p_holm"] = round(ph, 4)
        r["p_raw"] = round(r["p_raw"], 4)
    pd.DataFrame(tests).to_csv(OUT / "visible_vs_hidden_tests.csv", index=False)
    freq_cols = [c for c in hidden.columns if c.startswith("freq_")]
    summary = {
        "configuration": CONFIG, "seeds": list(map(int, ftc.SEEDS)), "obs_ablation": ABLATION,
        "tests": tests,
        "hidden_action_shares": {c[5:]: round(float(hidden[c].mean()), 4) for c in freq_cols},
        "visible_action_shares": {c[5:]: round(float(full[c].mean()), 4) for c in freq_cols if c in full},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(tests, indent=2))


if __name__ == "__main__":
    main()
