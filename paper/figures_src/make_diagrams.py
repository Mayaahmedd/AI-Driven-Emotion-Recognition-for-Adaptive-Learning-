"""Redraw Fig1-Fig3 of the paper as vector PDF and 600-dpi PNG.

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
plt.rcParams.update({
    "font.family": "Arial",
    "pdf.fonttype": 42,  # embed TrueType fonts
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

INK = "#1f1f1f"
SUB = "#3a3a3a"
LINE = "#4a4a4a"
FILL = {
    "perc": ("#E3EDF9", "#2F5D8C"),
    "dec": ("#ECE6F6", "#5B3F8C"),
    "env": ("#FBEEDD", "#8C5A1F"),
    "neutral": ("#F2F2F2", "#555555"),
    "green": ("#E4F1E4", "#2E6B30"),
}


def box(ax, x, y, w, h, title, lines=(), kind="neutral", title_size=10, line_size=8.5,
        pad_top=0.0, lw=1.2, zorder=2):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, zorder=zorder))
    n = len(lines)
    block = 0.34 + 0.27 * n
    top = y + h / 2 + block / 2 - pad_top
    ax.text(x + w / 2, top - 0.12, title, ha="center", va="center", fontsize=title_size,
            fontweight="bold", color=INK, zorder=zorder + 1)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 0.46 - 0.27 * i, line, ha="center", va="center",
                fontsize=line_size, color=SUB, zorder=zorder + 1)


def panel(ax, x, y, w, h, label, kind):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.2",
                                fc="white", ec=ec, lw=1.4, ls="-", zorder=1))
    ax.text(x + w / 2, y + h - 0.3, label, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=ec)


def arrow(ax, p, q, text=None, text_xy=None, dashed=False, color=LINE, rad=0.0, size=8,
          ha="center", italic=True):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.3,
                                 color=color, ls=(0, (4, 3)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}", zorder=4))
    if text:
        tx, ty = text_xy if text_xy else ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.17)
        ax.text(tx, ty, text, ha=ha, va="center", fontsize=size, color=SUB,
                style="italic" if italic else "normal", zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.6))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def new_axes(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 2)
    ax.set_ylim(0, h * 2)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------- Fig 1
def fig1():
    fig, ax = new_axes(7.2, 4.0)  # 14.4 x 8.0 units
    pw, ph, py = 4.3, 7.6, 0.2
    xs = (0.2, 5.05, 9.9)
    panel(ax, xs[0], py, pw, ph, "Perception", "perc")
    panel(ax, xs[1], py, pw, ph, "Adaptive decision making", "dec")
    panel(ax, xs[2], py, pw, ph, "Learning environment", "env")
    bw, bh = 3.7, 1.75
    ys = (5.0, 2.75, 0.5)

    def bx(i):
        return xs[i] + (pw - bw) / 2

    # Perception and environment flow upwards, decision flows downwards: one loop, no crossings.
    box(ax, bx(0), ys[2], bw, bh, "Learner webcam clip", ["10-s video", "sampled to 24 frames"], "perc")
    box(ax, bx(0), ys[1], bw, bh, "FER module", ["ResNet-50 + SE", "2-layer BiLSTM + attention"], "perc")
    box(ax, bx(0), ys[0], bw, bh, "Affect vector", ["engagement, confusion,", "frustration, boredom"], "perc")

    box(ax, bx(1), ys[0], bw, bh, "Learner state", ["mastery $k_t$", "+ four affect scores"], "dec")
    box(ax, bx(1), ys[1], bw, bh, "DQN tutoring policy", ["Q-network (64, 64)", "admissibility mask"], "dec")
    box(ax, bx(1), ys[2], bw, bh, "Pedagogical action", ["one of 8 interventions", "(hint, scaffold, ...)"], "dec")

    box(ax, bx(2), ys[2], bw, bh, "Synthetic learner", ["one of 10,000", "simulated learners"], "env")
    box(ax, bx(2), ys[1], bw, bh, "Learner response", ["mastery gain", "affect change"], "env")
    box(ax, bx(2), ys[0], bw, bh, "Reward", ["learning gain + engagement", "\u2212 negative-affect penalties"], "env")

    for i in (0, 2):
        cx = bx(i) + bw / 2
        arrow(ax, (cx, ys[2] + bh), (cx, ys[1]))
        arrow(ax, (cx, ys[1] + bh), (cx, ys[0]))
    cx = bx(1) + bw / 2
    arrow(ax, (cx, ys[0]), (cx, ys[1] + bh))
    arrow(ax, (cx, ys[1]), (cx, ys[2] + bh))
    mid0, mid2 = ys[0] + bh / 2, ys[2] + bh / 2
    arrow(ax, (bx(0) + bw, mid0), (bx(1), mid0))
    ax.text(4.78, mid0 + 0.32, "affect", ha="center", fontsize=8, color=SUB, style="italic")
    arrow(ax, (bx(1) + bw, mid2), (bx(2), mid2))
    ax.text(9.63, mid2 + 0.32, "$a_t$", ha="center", fontsize=8.5, color=SUB)
    arrow(ax, (bx(2), mid0), (bx(1) + bw, mid0), dashed=True)
    ax.text(9.63, mid0 + 0.55, "$r_t$,\n$s_{t+1}$", ha="center", va="center", fontsize=8.5, color=SUB, linespacing=1.3)
    save(fig, "Fig1")


# ---------------------------------------------------------------- Fig 2
def fig2():
    fig, ax = new_axes(7.4, 2.6)  # 14.8 x 5.2 units
    y, h = 1.6, 2.4
    w = 1.85
    gap = 0.22
    x0 = 0.15
    specs = [
        ("Input clip", ["24 frames", "224 x 224 RGB", "ImageNet norm."], "neutral"),
        ("ResNet-50", ["per frame,", "ImageNet init.,", "fine-tuned"], "perc"),
        ("SE block", ["channel", "attention", "(r = 16)"], "perc"),
        ("2-layer", ["BiLSTM", "256 per", "direction"], "dec"),
        ("Temporal", ["attention", "pooling"], "dec"),
        ("MLP head", ["4 sigmoid", "outputs"], "env"),
        ("Per-label", ["thresholds", "(tuned on", "validation)"], "env"),
    ]
    dims = ["24 x 3 x 224 x 224", "24 x 2048", "24 x 2048", "24 x 512", "1 x 512", "4 scores"]
    xs = []
    for i, (t, l, k) in enumerate(specs):
        x = x0 + i * (w + gap)
        xs.append(x)
        box(ax, x, y, w, h, t, l, k, title_size=9.5, line_size=8)
    for i in range(len(specs) - 1):
        a = (xs[i] + w, y + h / 2)
        b = (xs[i + 1], y + h / 2)
        arrow(ax, a, b)
        ax.text(xs[i] + w + gap / 2, y - 0.3, dims[i], ha="center", va="center", fontsize=7,
                color=SUB, rotation=0)
    # output labels
    out_x = xs[-1] + w / 2
    ax.text(out_x, y + h + 0.45, "boredom, engagement,\nconfusion, frustration (0/1)", ha="center",
            va="center", fontsize=8, color=INK)
    arrow(ax, (out_x, y + h), (out_x, y + h + 0.2))
    # stage labels
    stages = [(0, 0, "Input"), (1, 2, "Spatial features"), (3, 4, "Temporal modelling"),
              (5, 6, "Multi-label prediction")]
    for a, b, lab in stages:
        xa, xb = xs[a], xs[b] + w
        ax.plot([xa, xb], [0.75, 0.75], color=LINE, lw=1.0)
        ax.plot([xa, xa], [0.68, 0.82], color=LINE, lw=1.0)
        ax.plot([xb, xb], [0.68, 0.82], color=LINE, lw=1.0)
        ax.text((xa + xb) / 2, 0.42, lab, ha="center", va="center", fontsize=8.5, color=INK,
                fontweight="bold")
    ax.text(xs[0] + w / 2, y + h + 0.45, "training only: flip, colour,\nrotation, blur, crop",
            ha="center", va="center", fontsize=7.5, color=SUB, style="italic")
    save(fig, "Fig2")


# ---------------------------------------------------------------- Fig 3
def fig3():
    fig, ax = new_axes(7.4, 3.3)  # 14.8 x 6.6 units
    y, h = 2.9, 2.2
    specs = [
        (0.15, 2.6, "Learner video", ["24-frame window", "from webcam"], "neutral"),
        (3.15, 3.0, "FER perception", ["ResNet-50 + SE +", "2-layer BiLSTM +", "temporal attention"], "perc"),
        (6.55, 3.6, "FERAdapter", ["affect scores \u2192 state channels", "Rule B \u2192 emotion id $\\iota_t$",
                                     "admissibility mask"], "green"),
        (10.55, 4.1, "DQN decision layer", ["Q-network (64, 64)", "masked arg max over", "8 actions"], "dec"),
    ]
    for x, w, t, l, k in specs:
        box(ax, x, y, w, h, t, l, k, title_size=10, line_size=8.5)
    arrow(ax, (2.75, y + h / 2), (3.15, y + h / 2))
    ax.text(2.95, y + h + 0.3, "frames", ha="center", fontsize=8, color=SUB, style="italic")
    ax.plot([2.95, 2.95], [y + h + 0.12, y + h / 2 + 0.08], color=LINE, lw=0.6, ls=":")
    arrow(ax, (6.15, y + h / 2), (6.55, y + h / 2))
    ax.text(6.35, y + h + 0.3, "$\\mathbf{p}_t \\in [0,1]^4$", ha="center", fontsize=8.5, color=INK)
    ax.plot([6.35, 6.35], [y + h + 0.12, y + h / 2 + 0.08], color=LINE, lw=0.6, ls=":")
    arrow(ax, (10.15, y + h / 2), (10.55, y + h / 2))
    ax.text(10.35, y + h + 0.3, "$\\mathbf{o}_t \\in \\mathbb{R}^6$", ha="center", fontsize=8.5, color=INK)
    ax.plot([10.35, 10.35], [y + h + 0.12, y + h / 2 + 0.08], color=LINE, lw=0.6, ls=":")
    # learner bottom box
    box(ax, 0.15, 0.2, 14.5, 1.5, "Learner",
        ["mastery and affect change in response to the pedagogical action"], "env")
    arrow(ax, (12.6, y), (12.6, 1.7), text="pedagogical action $a_t$", text_xy=(11.35, 2.3))
    arrow(ax, (1.45, 1.7), (1.45, y), text="next window", text_xy=(2.35, 2.3))
    ax.text(7.4, 6.35, "Simulator mode: the synthetic learner supplies affect (Rule A).  "
            "Real-FER mode: the webcam path above supplies affect (Rule B).",
            ha="center", va="center", fontsize=7.8, color=SUB, style="italic")
    save(fig, "Fig3")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print("written to", OUT)
