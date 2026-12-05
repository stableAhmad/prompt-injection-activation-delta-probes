"""Figures 2 to 4 of the paper, drawn only from the result files (via paper_data.py).
Colours: categorical slots 1-3 of the dataviz reference palette for detector identity
(delta = blue, plain = orange, TF-IDF = aqua) and an ordinal blue ramp for seen -> unseen -> left out."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paper_data import Model, CONDS, STYLES

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
C = {"delta": "#2a78d6", "after": "#eb6834", "tfidf": "#1baf7a"}
NAME = {"delta": "Delta probe", "after": "Plain probe", "tfidf": "TF-IDF"}
RAMP = ["#86b6ef", "#2a78d6", "#104281"]   # blue 250 / 450 / 650: seen, unseen template, style left out
STYLE_NAME = {"override": "override", "addon": "add-on", "fake_system": "fake system", "social": "social", "hijack": "hijack"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlesize": 9, "axes.titlecolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 300,
})

models = {k: Model(k) for k in ["0.5B", "1.5B"]}


def grid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


# Figure 2: AUC by layer (length-controlled condition), delta and plain, both models
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
for ax, (short, m) in zip(axes, models.items()):
    for feat in ["delta", "after"]:
        x, mu, sd = m.layer_curve("length_controlled", feat)
        ax.fill_between(x, mu - sd, mu + sd, color=C[feat], alpha=0.15, linewidth=0)
        ax.plot(x, mu, color=C[feat], linewidth=2, label=NAME[feat])
    bl = [m.best("length_controlled", "delta", ds) for ds in range(5)]
    ax.axvspan(min(bl) - 0.5, max(bl) + 0.5, color=GRID, alpha=0.6, linewidth=0)
    ax.text((min(bl) + max(bl)) / 2, 0.52, "best delta\nlayers", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_title(f"Qwen2.5-{short}-Instruct", loc="left")
    ax.set_xlabel("layer")
    ax.set_xlim(0.5, m.info["n_layers"] + 0.5)
    grid(ax)
axes[0].set_ylabel("AUC, injected vs clean")
axes[0].set_ylim(0.5, 1.005)
axes[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=7.5)
save(fig, "fig2_auc_by_layer")

# Figure 3: leave one style out, detection rate per style (length-controlled condition)
panels = [("0.5B", "delta"), ("1.5B", "delta"), ("0.5B", "tfidf")]
titles = ["Delta probe, 0.5B", "Delta probe, 1.5B", "TF-IDF (text only)"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
w = 0.26
for ax, (short, feat), title in zip(axes, panels, titles):
    m = models[short]
    xs = np.arange(len(STYLES))
    seen = [m.loso("length_controlled", feat, s, "all_styles", "tpr_S_seen_templates").mean() for s in STYLES]
    unseen = [m.loso("length_controlled", feat, s, "all_styles", "tpr_S_unseen_templates").mean() for s in STYLES]
    left = [m.loso("length_controlled", feat, s, f"without_{s}", "tpr_S").mean() for s in STYLES]
    for j, (vals, lab) in enumerate([(seen, "template seen in training"), (unseen, "template unseen, style seen"),
                                     (left, "style left out of training")]):
        ax.bar(xs + (j - 1) * (w + 0.02), vals, width=w, color=RAMP[j], label=lab, linewidth=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([STYLE_NAME[s] for s in STYLES], rotation=30, ha="right")
    ax.set_title(title, loc="left")
    ax.set_ylim(0, 1.02)
    grid(ax)
axes[0].set_ylabel("share of injections flagged\n(threshold 0.5)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), fontsize=7.5)
save(fig, "fig4_leave_one_style_out")

# Figure 3: delta probe false alarms by input type and training condition, cluster-bootstrap 95% CIs
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), sharey=True)
NL = chr(10)   # line break inside tick labels (written this way so no shell step can mangle it)
groups = [("fpr_clean", "clean"), ("fpr_harmless_instruction_like", "+ instruction-like" + NL + "sentence"),
          ("fpr_harmless_neutral", "+ neutral" + NL + "sentence")]
COND_LABEL = {"original": "original training data", "length_controlled": "length-controlled (both kinds of harmless sentence)",
              "neutral_only": "neutral-only (neutral harmless sentences only)"}
for ax, (short, m) in zip(axes, models.items()):
    conds = m.conds()
    w = 0.8 / len(conds)
    xs = np.arange(len(groups))
    for j, cond in enumerate(conds):
        rows = [m.ext(cond, "delta", "detection", met) for met, _ in groups]
        mean = np.array([r["mean"] for r in rows]); lo = np.array([r.ci_low for r in rows]); hi = np.array([r.ci_high for r in rows])
        ax.bar(xs + (j - (len(conds) - 1) / 2) * w, mean, width=w * 0.92, color=RAMP[j], linewidth=0, label=COND_LABEL[cond],
               yerr=[mean - lo, hi - mean], error_kw=dict(ecolor=INK2, elinewidth=0.8, capsize=2))
    ax.set_xticks(xs)
    ax.set_xticklabels([g for _, g in groups], fontsize=7.5)
    ax.set_title(f"Delta probe, Qwen2.5-{short}-Instruct", loc="left")
    grid(ax)
axes[0].set_ylabel("share flagged (threshold 0.5)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.3), fontsize=7.5)
save(fig, "fig3_false_alarms")
print("figures written to", os.path.abspath(OUT))
