"""Figures 1 and 2 of the final report, from the committed review curves.

usage (repo root, repo venv): python experiments/paper/figures.py
writes results/figures/paper/fig_errors_vs_listening.pdf and fig_appendix_curves.pdf (plus PNG copies)

Errors left per consultation = share of errors left x (total errors / consultations), as in
experiments/lora_pilot/analysis/overview.py, so the 30-s values match the report (4.0, 6.4, 6.1, 5.1; 2.8 on turns).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from asrshift.paths import RESULTS_DIR

fin = json.loads((RESULTS_DIR / "tables" / "turbo-lora-mixed" / "verifier" / "curves.json").read_text())
start = json.loads((RESULTS_DIR / "tables" / "small" / "verifier" / "curves.json").read_text())
D = RESULTS_DIR / "figures" / "paper"
D.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555", "axes.linewidth": 0.6, "xtick.color": "#444", "ytick.color": "#444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
})

OURS, CONF, WHOLE, START = "#1f5fbf", "#d9731a", "#8a8a8a", "#222222"
XMAX = 120


def per_consult(c, key, err, method):
    meta = c["meta"][key]
    tot = meta[f"{err}_errors"] / meta["consultations"]
    xs = c["x_seconds"]
    ys = [v * tot for v in c[key][err][method]]
    pts = [(x, y) for x, y in zip(xs, ys) if x <= XMAX]
    return [p[0] for p in pts], [p[1] for p in pts]


def at(c, key, err, method, sec=30):
    xs, ys = per_consult(c, key, err, method)
    return ys[xs.index(sec)]


def panel(ax, key, err, title=None, labels=False):
    pol = "verifier" if key == "window" else "hybrid"
    unit = "windows" if key == "window" else "turns"
    lines = [
        (fin, pol, OURS, "-", 1.8, "Ours: verifier flags" + ("" if key == "window" else " (hybrid)")),
        (fin, "whisper_conf", CONF, "-", 1.3, "Ours, ranked by Whisper confidence"),
        (fin, "window_review", WHOLE, "-", 1.3, "Ours, re-listen to whole windows" if key == "window" else "Ours, re-listen to whole turns"),
        (start, pol, START, (0, (4, 2)), 1.2, "Start: Whisper small + its verifier"),
    ]
    for c, m, col, ls, lw, lab in lines:
        x, y = per_consult(c, key, err, m)
        ax.plot(x, y, color=col, ls=ls, lw=lw, label=lab, solid_capstyle="round")
    ax.axvline(30, color="#999", lw=0.7, ls=":", zorder=0)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(0, XMAX + 1, 30))
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    return lines


# ---- Figure 1: critical errors left, windows ----------------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 2.45))
panel(ax, "window", "critical")
ax.set_xlabel("Simulated listening time per consultation (s)")
ax.set_ylabel("Critical errors left\nper consultation")
# direct labels at 30 s for the three same-transcript policies and the start
for c, m, col, dy in ((fin, "verifier", OURS, -8), (fin, "whisper_conf", CONF, 8),
                      (fin, "window_review", WHOLE, -8), (start, "verifier", START, -8)):
    v = at(c, "window", "critical", m)
    ax.plot([30], [v], "o", ms=3.6, color=col, mec="white", mew=0.8, zorder=5)
    ax.annotate(f"{v:.1f}", (30, v), xytext=(4, dy), textcoords="offset points", ha="left", va="center", fontsize=7.5,
                color="#222", bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"), zorder=6)
ax.legend(loc="lower left", fontsize=7.2, handlelength=2.4, ncol=2, borderaxespad=0.3, columnspacing=1.2)
ax.set_ylim(0, 8.6)
fig.tight_layout(pad=0.3)
fig.savefig(D / "fig_errors_vs_listening.pdf")
fig.savefig(D / "fig_errors_vs_listening.png", dpi=200)
plt.close(fig)

# ---- Figure 2: 2x2 appendix curves ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.3), sharex=True)
for i, key in enumerate(("window", "turn")):
    for j, err in enumerate(("weighted", "critical")):
        ax = axes[i, j]
        unit = "30-s windows" if key == "window" else "speaker turns"
        what = "clinically weighted errors" if err == "weighted" else "critical errors"
        panel(ax, key, err, title=f"{unit}: {what}")
        if j == 0:
            ax.set_ylabel("Left per consultation")
        if i == 1:
            ax.set_xlabel("Simulated listening time (s)")
h, l = axes[1, 1].get_legend_handles_labels()
l[0] = "Ours: verifier flags (hybrid on turns)"; l[2] = "Ours, re-listen to whole window / turn"
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.2, handlelength=2.4, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(pad=0.3, rect=(0, 0.08, 1, 1))
fig.savefig(D / "fig_appendix_curves.pdf")
fig.savefig(D / "fig_appendix_curves.png", dpi=200)
plt.close(fig)

# ---- numbers at 30 s, to check against the paper's text --------------------------------------------
for key in ("window", "turn"):
    pol = "verifier" if key == "window" else "hybrid"
    for err in ("critical", "weighted"):
        print(key, err, "ours %.2f  conf %.2f  whole %.2f  start %.2f" % (
            at(fin, key, err, pol), at(fin, key, err, "whisper_conf"), at(fin, key, err, "window_review"),
            at(start, key, err, pol)))
