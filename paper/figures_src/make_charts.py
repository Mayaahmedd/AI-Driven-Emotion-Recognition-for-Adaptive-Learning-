"""Regenerate the data figures of the paper (Fig4-Fig8) as vector PDF and 600-dpi PNG.

Run from the repository root after the RL re-run has finished:
    .venv/bin/python paper/figures_src/make_charts.py

Inputs
  Fig4, Fig5: FER_Module/exp38_.../results/{test_predictions.csv, train_log.json}
  Fig6: RL_Module/logs/monitor_final_thesis_B_realistic_mixed_s*.monitor.csv (10 seeds)
        + RL_Module/figures/final_thesis_algorithm_comparison/algorithm_comparison_results.csv
  Fig7: RL_Module/final_thesis_comparison/final_comparison_results.csv
  Fig8: policy probe of the ten Configuration-B DQN checkpoints (see fig8 docstring)
Figures carry no titles (captions are in the manuscript), use Arial, and use
hatching or markers in addition to colour.
"""
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "src"
OUT.mkdir(parents=True, exist_ok=True)
EXP38 = ROOT / "FER_Module" / "exp38_multilabel_resnet_se_bilstm2_attention_24frames" / "results"
RL = ROOT / "RL_Module"
SEEDS = [7, 13, 21, 42, 99, 314, 555, 777, 888, 999]

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
})
BLUE, ORANGE, GREEN, PURPLE, RED, GREY = "#2F6DB5", "#D9822B", "#3A8F4A", "#6A4C9C", "#B8433A", "#666666"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig4():
    df = pd.read_csv(EXP38 / "test_predictions.csv")
    labels = ["Boredom", "Engagement", "Confusion", "Frustration"]
    P, R, F = [], [], []
    for L in labels:
        y, p = df[f"true_{L}"].values, df[f"pred_{L}"].values
        tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        P.append(pr); R.append(rc); F.append(2 * pr * rc / max(pr + rc, 1e-9))
    x = np.arange(4); w = 0.26
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    for k, (vals, lab, col, hat) in enumerate([(P, "Precision", BLUE, ""), (R, "Recall", GREEN, "///"),
                                                (F, "F1", RED, "...")]):
        bars = ax.bar(x + (k - 1) * w, vals, w, label=lab, color=col, edgecolor="black", lw=0.5, hatch=hat)
        if lab == "F1":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Score")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.yaxis.grid(True, lw=0.4, color="#dddddd"); ax.set_axisbelow(True)
    save(fig, "unused_per_label_bars")


def fig5():
    log = json.load(open(EXP38 / "train_log.json"))
    ep = [r["epoch"] for r in log]
    loss = [r["train_loss"] for r in log]
    mf1 = [r["macro_f1"] for r in log]
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    l1, = ax.plot(ep, loss, "-o", color=RED, ms=4, lw=1.4, label="Training loss")
    l2, = ax2.plot(ep, mf1, "--s", color=BLUE, ms=4, lw=1.4, label="Validation Macro F1")
    best = ep[int(np.argmax(mf1))]
    ax.axvline(best, color=GREY, ls=":", lw=1)
    ax.text(best + 0.08, 0.30, "selected\ncheckpoint", fontsize=8.5, color=GREY, va="center")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss"); ax2.set_ylabel("Validation Macro F1")
    ax.set_xticks(ep); ax.set_ylim(0, max(loss) * 1.1); ax2.set_ylim(0, 0.6)
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], frameon=False, loc="lower left")
    save(fig, "Fig4")


def _monitor_curve(seed, window=50, grid=np.arange(2500, 50001, 500)):
    f = glob.glob(str(RL / "logs" / f"monitor_final_thesis_B_realistic_mixed_s{seed}_seed{seed}.monitor.csv"))[0]
    m = pd.read_csv(f, skiprows=1)
    steps = m["l"].cumsum().values
    roll = m["r"].rolling(window, min_periods=10).mean().values
    return np.interp(grid, steps, roll), grid


def fig6():
    curves = []
    for s in SEEDS:
        c, grid = _monitor_curve(s)
        curves.append(c)
    C = np.vstack(curves); mu = C.mean(0); se = C.std(0, ddof=1) / np.sqrt(len(C))
    res = pd.read_csv(RL / "figures" / "final_thesis_algorithm_comparison" / "algorithm_comparison_results.csv")
    b = res[res["configuration"] == "B_realistic_mixed"]
    rule = b[b["algorithm"] == "Rule"]["mean_episode_reward"].mean()
    rnd = b[b["algorithm"] == "Random"]["mean_episode_reward"].mean()
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    ax.fill_between(grid, mu - 1.96 * se, mu + 1.96 * se, color=BLUE, alpha=0.18, lw=0)
    ax.plot(grid, mu, color=BLUE, lw=1.5, label="DQN policy (training episodes)")
    ax.axhline(rule, color=ORANGE, ls="--", lw=1.3, label=f"Rule-based expert (evaluation mean {rule:.2f})")
    ax.axhline(rnd, color=GREEN, ls=":", lw=1.6, label=f"Random policy (evaluation mean {rnd:.2f})")
    ax.set_xlabel("Training step"); ax.set_ylabel("Episode reward\n(rolling mean of 50 episodes)")
    ax.set_xlim(0, 50000)
    ax.legend(frameon=False, loc="lower right")
    ax.yaxis.grid(True, lw=0.4, color="#dddddd"); ax.set_axisbelow(True)
    save(fig, "Fig5")


def fig7():
    res = pd.read_csv(RL / "final_thesis_comparison" / "final_comparison_results.csv")
    data = [res[res["configuration"] == c]["learning_gain"].values for c in ("A_stable_canonical", "B_realistic_mixed")]
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    parts = ax.violinplot(data, positions=[1, 2], showextrema=False, widths=0.7)
    for pc, col, hat in zip(parts["bodies"], (PURPLE, ORANGE), ("", "///")):
        pc.set_facecolor(col); pc.set_alpha(0.25); pc.set_edgecolor(col); pc.set_hatch(hat)
    ax.boxplot(data, positions=[1, 2], widths=0.18, showfliers=False,
               medianprops=dict(color="black"), boxprops=dict(lw=0.9), whiskerprops=dict(lw=0.9))
    rng = np.random.default_rng(0)
    for i, (d, mk) in enumerate(zip(data, ("o", "s")), start=1):
        ax.scatter(i + rng.uniform(-0.06, 0.06, len(d)), d, s=14, marker=mk, color="black", zorder=3)
    ax.set_xticks([1, 2], ["Configuration A\n(canonical learner)", "Configuration B\n(mixed population)"])
    ax.set_ylabel("Normalised learning gain\n(per seed)")
    ax.yaxis.grid(True, lw=0.4, color="#dddddd"); ax.set_axisbelow(True)
    save(fig, "Fig6")


def fig8(n_per_state=2000):
    """Policy probe: query the ten Configuration-B DQN policies on states sampled per emotion.

    In evaluation rollouts the simulated learner is labelled 'engaged' on >99.9 % of steps,
    so rollout counts cannot show behaviour under other emotions. Instead, for each emotion
    identifier we sample observations consistent with Rule A and record the greedy masked
    action of each trained policy (cooldowns are not modelled in the probe).
    """
    import sys
    sys.path.insert(0, str(ROOT))
    from RL_Module.agents.dqn_agent import DQNAgent
    res = pd.read_csv(RL / "figures" / "final_thesis_algorithm_comparison" / "algorithm_comparison_results.csv")
    ck = res[(res["configuration"] == "B_realistic_mixed") & (res["algorithm"] == "DQN")]
    rng = np.random.default_rng(2024)
    U = rng.uniform
    emos = ["confused", "bored", "frustrated", "engaged"]
    eid = {"confused": 0, "bored": 1, "frustrated": 2, "engaged": 3}

    def sample(e):
        k, eng = U(0, 1), U(0, 1)
        if e == "frustrated":
            f, c, b = U(0.6, 1), U(0, 1), U(0, 1)
        elif e == "confused":
            f, c, b = U(0, 0.6), U(0.5, 1), U(0, 1)
        elif e == "bored":
            f, c, b = U(0, 0.6), U(0, 0.5), U(0.5, 1)
        else:
            f, c, b = U(0, 0.6), U(0, 0.5), U(0, 0.5)
        return np.array([k, eng, f, c, b, eid[e]], dtype=np.float32)

    acts = ["hint", "scaffold", "encouragement", "simplify_problem", "harder_problem", "break", "explanation", "no_action"]
    act_lab = ["hint", "scaffold", "encourage", "simplify", "harder", "break", "explain", "no action"]
    M = np.zeros((4, 8))
    for path in ck["dqn_checkpoint"]:
        agent = DQNAgent(); agent.load_checkpoint(path)
        for i, e in enumerate(emos):
            for _ in range(n_per_state):
                o = sample(e)
                mask = np.ones(8, dtype=np.int8)
                if e == "frustrated" or o[2] > 0.6:
                    mask[4] = 0
                M[i, agent.predict(o, mask)] += 1
    M /= M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 2.4))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(8):
            if M[i, j] >= 0.05:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if M[i, j] > 0.55 else "black")
    ax.set_xticks(range(8), act_lab, rotation=30, ha="right")
    ax.set_yticks(range(4), [e.capitalize() for e in emos])
    ax.set_xlabel("Action"); ax.set_ylabel("Emotion identifier")
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Share of probes", fontsize=8.5)
    save(fig, "Fig7")
    rollout = pd.concat([pd.read_csv(RL / "logs" / f"steps_DQN_seed{s}.csv", usecols=["action_name", "emotion_name"]) for s in SEEDS])
    return M, rollout["emotion_name"].value_counts().to_dict(), rollout["action_name"].value_counts(normalize=True)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["5", "6", "7", "8"]  # fig5 -> Fig4.pdf, fig6 -> Fig5, fig7 -> Fig6, fig8 -> Fig7
    for w in which:
        r = {"4": fig4, "5": fig5, "6": fig6, "7": fig7, "8": fig8}[w]()
        if w == "8":
            M, counts, overall = r
            print("probe rows (confused, bored, frustrated, engaged):")
            print(np.round(M, 3)); print("counts", counts); print("overall action shares:\n", overall.round(4))
    print("done", which)
