"""Draw Fig1-Fig3 of the paper as vector PDF and 600-dpi PNG.

Every figure is drawn at its final printed width (the sn-jnl text width, 31 pc
= 5.15 in), so the font sizes below are the printed sizes. Discover AI asks
for Helvetica/Arial lettering at 8-12 pt with minimal size variation; all text
here is Arial at 8-9.5 pt.

Run from the repository root:
    .venv/bin/python paper/figures_src/make_diagrams.py
Outputs go to paper/src/ (Fig1/2/3 .pdf and .png).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "src"
OUT.mkdir(parents=True, exist_ok=True)
TW = 5.1  # drawing width in inches (text width is 5.15 in)
MG = 0.03  # margin so outer borders are not clipped
CW = TW - 2 * MG  # usable content width
plt.rcParams.update({
    "font.family": "Arial",
    "pdf.fonttype": 42,  # embed TrueType fonts
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

T_SIZE, B_SIZE, P_SIZE, A_SIZE = 9, 8, 9.5, 8  # title, body, panel label, annotation (pt)
STEP = 0.15  # inches between body lines
INK, SUB, LINE = "#1f1f1f", "#333333", "#444444"
FILL = {
    "perc": ("#E3EDF9", "#2F5D8C"),
    "dec": ("#ECE6F6", "#5B3F8C"),
    "env": ("#FBEEDD", "#8C5A1F"),
    "neutral": ("#F2F2F2", "#555555"),
    "green": ("#E4F1E4", "#2E6B30"),
}


def canvas(h):
    fig = plt.figure(figsize=(TW, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-MG, TW - MG)
    ax.set_ylim(-MG, h - MG)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, lines=(), kind="neutral"):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=1.0, zorder=2))
    block = 0.16 + STEP * len(lines)
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top - 0.07, title, ha="center", va="center", fontsize=T_SIZE,
            fontweight="bold", color=INK, zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 0.07 - 0.17 - STEP * i, line, ha="center", va="center",
                fontsize=B_SIZE, color=SUB, zorder=3)


def panel(ax, x, y, w, h, label, kind):
    _, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="white", ec=ec, lw=1.1, zorder=1))
    ax.text(x + w / 2, y + h - 0.14, label, ha="center", va="center", fontsize=P_SIZE,
            fontweight="bold", color=ec)


def arrow(ax, p, q, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=LINE,
                                 ls=(0, (3, 2)) if dashed else "-", zorder=4,
                                 shrinkA=0, shrinkB=0))


def note(ax, x, y, text, ha="center", italic=True, size=A_SIZE, color=SUB):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
            style="italic" if italic else "normal", zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.5))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", pad_inches=0)
    fig.savefig(OUT / f"{name}.png", dpi=600, pad_inches=0)
    plt.close(fig)


def fig1():
    fig, ax = canvas(3.3)
    gap, pw, ph, py = 0.15, (CW - 0.3) / 3, 3.2, 0.02
    xs = [0.0 + i * (pw + gap) for i in range(3)]
    for x, lab, k in zip(xs, ("Perception", "Decision making", "Learning environment"),
                         ("perc", "dec", "env")):
        panel(ax, x, py, pw, ph, lab, k)
    bw, bh, m = pw - 0.18, 0.8, 0.09
    rows = (2.12, 1.15, 0.18)
    bx = [x + m for x in xs]
    # perception and environment flow upwards; decision flows downwards -> one loop
    box(ax, bx[0], rows[2], bw, bh, "Webcam clip", ["10-s video,", "24 sampled frames"], "perc")
    box(ax, bx[0], rows[1], bw, bh, "FER module", ["ResNet-50 + SE", "BiLSTM + attention"], "perc")
    box(ax, bx[0], rows[0], bw, bh, "Affect vector", ["engagement, confusion,", "frustration, boredom"], "perc")
    box(ax, bx[1], rows[0], bw, bh, "Learner state", ["mastery $k_t$ +", "4 affect scores"], "dec")
    box(ax, bx[1], rows[1], bw, bh, "DQN policy", ["Q-network (64, 64)", "admissibility mask"], "dec")
    box(ax, bx[1], rows[2], bw, bh, "Pedagogical action", ["1 of 8 interventions"], "dec")
    box(ax, bx[2], rows[2], bw, bh, "Synthetic learner", ["1 of 10,000", "simulated learners"], "env")
    box(ax, bx[2], rows[1], bw, bh, "Learner response", ["mastery gain,", "affect change"], "env")
    box(ax, bx[2], rows[0], bw, bh, "Reward", ["learning gain,", "engagement,", "− negative affect"], "env")
    for i in (0, 2):
        cx = bx[i] + bw / 2
        arrow(ax, (cx, rows[2] + bh), (cx, rows[1]))
        arrow(ax, (cx, rows[1] + bh), (cx, rows[0]))
    cx = bx[1] + bw / 2
    arrow(ax, (cx, rows[0]), (cx, rows[1] + bh))
    arrow(ax, (cx, rows[1]), (cx, rows[2] + bh))
    y0, y2 = rows[0] + bh * 0.4, rows[2] + bh * 0.4
    arrow(ax, (bx[0] + bw, y0), (bx[1], y0))
    arrow(ax, (bx[1] + bw, y2), (bx[2], y2))
    arrow(ax, (bx[2], rows[0] + bh * 0.4), (bx[1] + bw, rows[0] + bh * 0.4), dashed=True)
    g1, g2 = (bx[0] + bw + bx[1]) / 2, (bx[1] + bw + bx[2]) / 2
    note(ax, g1, y0 + 0.17, "affect")
    note(ax, g2, y2 + 0.17, "$a_t$")
    note(ax, g2, y0 + 0.17, "$r_t$, $s_{t+1}$")
    save(fig, "Fig1")


def fig2():
    fig, ax = canvas(2.85)
    w, h, gap = 1.08, 1.0, (CW - 4 * 1.08) / 3
    xs = [i * (w + gap) for i in range(4)]
    y1, y2 = 1.45, 0.1
    top = [("Input clip", ["24 frames, 224²", "ImageNet norm."], "neutral"),
           ("ResNet-50", ["per frame,", "out 24 × 2048"], "perc"),
           ("SE block", ["channel", "attention, r = 16"], "perc"),
           ("2-layer BiLSTM", ["256 per direction,", "out 24 × 512"], "dec")]
    for x, (t, l, k) in zip(xs, top):
        box(ax, x, y1, w, h, t, l, k)
    bottom = [("Labels (0/1)", ["boredom,", "engagement,", "confusion,", "frustration"], "neutral"),
              ("Thresholds", ["per label,", "from validation"], "env"),
              ("MLP head", ["4 sigmoid", "scores"], "env"),
              ("Attention", ["temporal pooling,", "out 1 × 512"], "dec")]
    for x, (t, l, k) in zip(xs, bottom):
        box(ax, x, y2, w, h, t, l, k)
    for i in range(3):
        arrow(ax, (xs[i] + w, y1 + h / 2), (xs[i + 1], y1 + h / 2))
        arrow(ax, (xs[i + 1], y2 + h / 2), (xs[i] + w, y2 + h / 2))
    arrow(ax, (xs[3] + w / 2, y1), (xs[3] + w / 2, y2 + h))
    note(ax, CW / 2, 2.68, "Augmentation during training only: flip, brightness/contrast, rotation, blur, crop")
    save(fig, "Fig2")


def fig3():
    fig, ax = canvas(2.6)
    y, h, gap = 1.15, 0.85, 0.13
    widths = [0.98, 1.19, 1.29, 1.19]
    xs = [0.0]
    for wd in widths[:-1]:
        xs.append(xs[-1] + wd + gap)
    specs = [("Learner video", ["24-frame window", "from webcam"], "neutral"),
             ("FER perception", ["ResNet-50 + SE", "+ BiLSTM", "+ attention"], "perc"),
             ("FERAdapter", ["affect → state", "Rule B → emotion id", "action mask"], "green"),
             ("DQN policy", ["Q-network (64, 64)", "masked arg max", "over 8 actions"], "dec")]
    for x, wd, (t, l, k) in zip(xs, widths, specs):
        box(ax, x, y, wd, h, t, l, k)
    labels = ["frames", "$\\mathbf{p}_t \\in [0,1]^4$", "$\\mathbf{o}_t \\in \\mathbb{R}^6$"]
    for i in range(3):
        a = xs[i] + widths[i]
        arrow(ax, (a, y + h / 2), (xs[i + 1], y + h / 2))
        gx = (a + xs[i + 1]) / 2
        ax.plot([gx, gx], [y + h + 0.06, y + h / 2 + 0.05], color=LINE, lw=0.6, ls=":")
        note(ax, gx, y + h + 0.14, labels[i], italic=(i == 0), color=INK if i else SUB)
    box(ax, 0.0, 0.02, CW, 0.5, "Learner", ["mastery and affect change after each action"], "env")
    dq = xs[3] + widths[3] / 2
    arrow(ax, (dq, y), (dq, 0.52))
    note(ax, dq - 0.08, 0.85, "action $a_t$", ha="right")
    vx = xs[0] + widths[0] / 2
    arrow(ax, (vx, 0.52), (vx, y))
    note(ax, vx + 0.08, 0.85, "next window", ha="left")
    note(ax, CW / 2, 2.5, "Simulator mode: the synthetic learner supplies affect (Rule A).")
    note(ax, CW / 2, 2.35, "Real-FER mode: the webcam path above supplies affect (Rule B).")
    save(fig, "Fig3")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print("written to", OUT)
