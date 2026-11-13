"""
make_figures.py — Figuras do artigo (PDF vetorial + PNG de pré-visualização).

Usa as previsões em cache de bootstrap_ci.py (checkpoints_v2/predictions/*.npy).

Saída em "../Classification plants with esp32/figures/" (pasta do artigo, fora
do repositório; pode ser trocada com a variável PAPER_FIGURES_DIR):
    fig_confusion_mixed.pdf          matriz do modelo embarcado (misto), 1 coluna
    fig_confusion_mixed_vs_int8.pdf  misto × int8 puro lado a lado, 2 colunas

Uso:
    python make_figures.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from sklearn.metrics import confusion_matrix

from config import CHECKPOINTS, CLASS_NAMES, NUM_CLASSES
from dataset import load_crop_index

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# O artigo (LaTeX) fica fora do repositório, numa pasta ao lado dele.
# Para gravar em outro lugar: defina a variável de ambiente PAPER_FIGURES_DIR.
OUT_DIR = os.environ.get(
    "PAPER_FIGURES_DIR",
    os.path.join(os.path.dirname(ROOT), "Classification plants with esp32", "figures"),
)
PRED    = os.path.join(CHECKPOINTS, "predictions")

COL_W  = 3.5    # largura de uma coluna do elsarticle 5p (pol.)
PAGE_W = 7.2    # largura da página (figure*)

# Rampa sequencial de um só tom (azul), claro -> escuro; zero quase na cor do fundo.
CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                 "#256abf", "#184f95", "#0d366b"])
INK, MUTED = "#1f1f1f", "#6b6b6b"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.5,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "pdf.fonttype": 42,   # fontes TrueType embutidas (exigência comum das editoras)
    "ps.fonttype": 42,
})


def row_normalized(y, p):
    cm = confusion_matrix(y, p, labels=list(range(NUM_CLASSES)))
    return 100.0 * cm / cm.sum(axis=1, keepdims=True), cm


def draw(ax, pct, title=None, show_ylabels=True):
    im = ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
    # rótulos seletivos: só células >= 1% (zeros ficam limpos)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = pct[i, j]
            if v < 0.5:
                continue
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if v >= 45 else INK,
                    fontweight="bold" if i == j else "normal")
    ticks = range(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks)
    ax.set_yticklabels(CLASS_NAMES if show_ylabels else [])
    ax.set_xlabel("Predicted class")
    if show_ylabels:
        ax.set_ylabel("True class")
    # separadores finos entre células (espaço da cor do fundo)
    ax.set_xticks(np.arange(-.5, NUM_CLASSES, 1), minor=True)
    ax.set_yticks(np.arange(-.5, NUM_CLASSES, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    if title:
        ax.set_title(title, fontsize=8, color=INK, pad=4)
    return im


def colorbar(fig, im, ax):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Share of true-class crops (%)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), bbox_inches="tight",
                    dpi=300, pad_inches=0.02)
    plt.close(fig)
    print(f"[fig] {os.path.join(OUT_DIR, name)}.pdf")


def main():
    y = np.array([c for _, c in load_crop_index()["test"]])
    preds = {k: np.load(os.path.join(PRED, f"student_kd_{k}.npy")) for k in ("mixed", "int8")}
    for k, p in preds.items():
        assert len(p) == len(y), k

    # Figura 1 — modelo embarcado
    pct, _ = row_normalized(y, preds["mixed"])
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.95))
    im = draw(ax, pct)
    colorbar(fig, im, ax)
    save(fig, "fig_confusion_mixed")

    # Figura 2 — misto × int8 puro
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, PAGE_W * 0.46),
                             gridspec_kw={"wspace": 0.08})
    for ax, (k, title, ylab) in zip(axes, [("mixed", "(a) Selective mixed precision (deployed)", True),
                                          ("int8", "(b) Full-integer (INT8)", False)]):
        pct, _ = row_normalized(y, preds[k])
        im = draw(ax, pct, title, show_ylabels=ylab)
    colorbar(fig, im, axes.tolist())
    save(fig, "fig_confusion_mixed_vs_int8")

    # números citados no texto
    for k in ("mixed", "int8"):
        pct, _ = row_normalized(y, preds[k])
        print(f"[recall {k}] " + ", ".join(f"{n} {pct[i, i]:.0f}%" for i, n in enumerate(CLASS_NAMES)))
    pct, _ = row_normalized(y, preds["mixed"])
    off = [(pct[i, j], CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(NUM_CLASSES)
           for j in range(NUM_CLASSES) if i != j]
    print("[maiores confusões, misto] " + "; ".join(f"{a}->{b} {v:.0f}%" for v, a, b in sorted(off)[-6:][::-1]))

    fig_latency()
    fig_system()


# ──────────────────────────────────────────────────────────────
# Latência por tipo de operação (medida na placa)
# ──────────────────────────────────────────────────────────────

# Profiler do firmware (OpProfiler, src/main.cpp), ESP32-CAM 240 MHz, arena na PSRAM.
# op: (nº de ops, ms no modelo misto, ms no int8 puro); 0 = op ausente no modelo.
LATENCY_MS = {
    "CONV_2D":           (35, 1094.9, 979.2),
    "DEPTHWISE_CONV_2D": (17,  338.5, 213.7),
    "ADD":               (11,   52.8,  54.2),
    "DEQUANTIZE":        (1,    29.7,   0.0),
    "QUANTIZE":          ("3/2", 17.8,  2.9),   # 3 no misto, 2 no int8
    "MEAN":              (1,    16.1,  15.3),
    "MUL":               (1,    15.3,  15.2),
    "FULLY_CONNECTED":   (1,     1.9,   1.9),
}
C_MIXED, C_INT8 = "#2a78d6", "#eb6834"   # slots 1 e 2 da paleta categórica validada


def fig_latency():
    ops = list(LATENCY_MS)
    labels = [f"{o} ($\\times${n})" if n else o for o, (n, _, _) in LATENCY_MS.items()]
    mixed = np.array([v[1] for v in LATENCY_MS.values()])
    int8  = np.array([v[2] for v in LATENCY_MS.values()])
    y = np.arange(len(ops))[::-1]
    h = 0.38

    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    tot_m, tot_i = mixed.sum(), int8.sum()
    ax.barh(y + h / 2, mixed, h - 0.04, color=C_MIXED, label=f"Mixed precision ({tot_m:,.0f} ms)")
    ax.barh(y - h / 2, int8, h - 0.04, color=C_INT8, hatch="////", edgecolor="white",
            linewidth=0, label=f"Full INT8 ({tot_i:,.0f} ms)")
    for yy, vm, vi in zip(y, mixed, int8):
        ax.text(vm + 12, yy + h / 2, f"{vm:.0f}" if vm >= 1 else "", va="center", fontsize=5.8, color=INK)
        ax.text(vi + 12, yy - h / 2, f"{vi:.0f}" if vi > 0 else "–", va="center", fontsize=5.8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.3)
    ax.set_xlabel("Time per inference (ms)")
    ax.set_xlim(0, 1250)
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=6.3, handlelength=1.6)
    save(fig, "fig_latency_ops")


# ──────────────────────────────────────────────────────────────
# Diagrama do sistema embarcado
# ──────────────────────────────────────────────────────────────

def fig_system():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(PAGE_W, 2.25))
    ax.set_xlim(0, 100); ax.set_ylim(0, 33); ax.axis("off")
    FILL, EDGE, ACC = "#f3f7fd", "#9ec5f4", "#184f95"

    def box(x, y, w, h, title, lines, fill=FILL, edge=EDGE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fill, ec=edge, lw=0.8))
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=7.2,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.0, "\n".join(lines), ha="center", va="top",
                fontsize=5.7, color=INK, linespacing=1.35)

    def arrow(p, q, label=None, dy=1.2, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                     color=MUTED, shrinkA=0, shrinkB=0,
                                     connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, label, ha="center",
                    va="bottom", fontsize=5.6, color=MUTED)

    # contorno da placa
    ax.add_patch(FancyBboxPatch((0.6, 0.6), 80.2, 31.8, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="none", ec=MUTED, lw=0.6, ls=(0, (3, 2))))
    ax.text(1.8, 31.6, "AI-Thinker ESP32-CAM  (ESP32 240 MHz, 520 KB SRAM, 4 MB PSRAM)",
            ha="left", va="top", fontsize=6.3, color=MUTED, style="italic")

    Y, H, W = 11.5, 13.5, 14.8
    xs = [2.2, 18.7, 35.2, 51.7]   # câmera, pré-proc., inferência, pós-proc.
    box(xs[0], Y, W, H, "Camera", ["OV2640", "RGB565 320×240", "2 frame buffers", "in PSRAM"])
    box(xs[1], Y, W, H, "Preprocessing", ["240×240 center crop", "bilinear → 96×96", "uint8 RGB", "26 ms"])
    box(xs[2], Y, W, H, "Inference", ["TFLite Micro + esp-nn", "MobileNetV2 α=0.35", "mixed prec., 618 KB",
                                      "arena 353 KB · 1.57 s"], fill="#e3eefc", edge=ACC)
    box(xs[3], Y, W, H, "Post-processing", ["softmax", "top-3 classes", "+ timings"])
    box(68.2, Y, 11.4, H, "Web server", ["Wi-Fi AP", "HTTP task", "/result.json", "/frame.jpg"])

    for a, b in zip(xs[:-1], xs[1:]):
        arrow((a + W, Y + H / 2), (b, Y + H / 2))
    arrow((xs[3] + W, Y + H / 2), (68.2, Y + H / 2))

    # ramo do JPEG: o mesmo quadro classificado vai para a página
    jx, jy, jw, jh = 18.7, 2.4, 31.3, 6.0
    ax.add_patch(FancyBboxPatch((jx, jy), jw, jh, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="white", ec=EDGE, lw=0.8))
    ax.text(jx + jw / 2, jy + jh / 2, "JPEG encoding of the same frame (quality 80)",
            ha="center", va="center", fontsize=6.1, color=INK)
    ax.add_patch(FancyArrowPatch((xs[0] + W / 2, Y), (jx, jy + jh / 2), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color=MUTED,
                                 connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
    ax.add_patch(FancyArrowPatch((jx + jw, jy + jh / 2), (68.2 + 5.7, Y), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color=MUTED,
                                 connectionstyle="angle,angleA=0,angleB=-90,rad=0"))

    # saídas fora da placa
    box(84.0, 22.0, 15.4, 9.5, "Serial (USB)", ["115200 baud", "class + timings"], fill="white")
    box(84.0, 3.0, 15.4, 9.5, "Smartphone", ["browser, polls 400 ms", "frame + top-3"], fill="white")
    arrow((68.2 + 11.4, Y + 3), (84.0, 7.75))
    ax.text(81.4, 15.0, "Wi-Fi", ha="left", va="center", fontsize=5.6, color=MUTED)
    # serial: sai por cima do pós-processamento (não cruza nenhuma outra seta)
    ax.add_patch(FancyArrowPatch((xs[3] + W / 2, Y + H), (84.0, 27.5), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.8, color=MUTED, ls=(0, (2, 1.5)),
                                 connectionstyle="angle,angleA=90,angleB=180,rad=0"))
    save(fig, "fig_system")


if __name__ == "__main__":
    if "--only-new" in sys.argv:
        fig_latency(); fig_system()
    else:
        main()
