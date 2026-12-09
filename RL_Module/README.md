# RL_Module — Adaptive Tutoring via Reinforcement Learning

MDP-based adaptive tutor parallel to `FER_Module/`. The FER module outputs one of four emotions; this module learns which teaching action to take.

## Setup

```bash
cd /path/to/AI-Driven-Emotion-Recognition-for-Adaptive-Learning-
python3 -m venv RL_Module/.venv
source RL_Module/.venv/bin/activate
pip install -r RL_Module/requirements.txt
export PYTHONPATH="$(pwd)"
```

## Paper results

```bash
export PYTHONPATH="$(pwd)"
# Configurations A and B: train DQN (10 seeds), select checkpoints, evaluate, test generalisation
python -m RL_Module.final_thesis_comparison --phase all --no-import-legacy
# DQN vs rule-based expert vs random, Welch t-tests with Holm correction
python -m RL_Module.final_thesis_algorithm_comparison --phase all
```

Outputs live in `RL_Module/final_thesis_comparison/` and `RL_Module/figures/final_thesis_algorithm_comparison/`.

## Run tests

```bash
pytest RL_Module/tests/ -q
```

## Layout

| Drawer | Purpose |
|--------|---------|
| `mdp_definition.py` | MDP constants — single source of truth |
| `config.py` | Seeds, hyperparams, paths |
| `environment/` | Gymnasium `StudentEnv`, synthetic students |
| `reward/` | Weighted reward with thesis citations |
| `agents/` | DQN, rule (ERT), random |
| `evaluation/` | Metrics, plots, live viewer |
| `fer_interface/` | FER adapter (synthetic or live) |
| `explainability/` | JSONL action explanations |
| `logging_utils/` | CSV step/episode/summary logs |

Note: `logging_utils/` avoids shadowing Python's stdlib `logging` module.

## Outputs

- `RL_Module/logs/steps_{ALGO}_seed{N}.csv`
- `RL_Module/logs/episodes_{ALGO}_seed{N}.csv`
- `RL_Module/logs/summary.csv`
- `RL_Module/logs/explanations_{ALGO}.jsonl`
- `RL_Module/models/{algorithm}_{seed}/`

## Live viewer (during training)

```bash
python -m RL_Module.evaluation.live_viewer --algo DQN --seed 42
```

Reads step CSV logs written during DQN training runs.
