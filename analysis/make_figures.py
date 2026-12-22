"""Figures for the CA2 paper, drawn from the tables written by run_analysis.py.

Usage (from the repository root, after analysis/run_analysis.py):
    python analysis/make_figures.py

Writes PDF (vector, for the paper) and PNG (preview) versions to analysis/output/figures/.
Sized for one ACM column (3.33 in wide) or the full page width (7 in), 8 pt text.

  fig1_flip_vs_noise         order and default flip rates against repeat noise, 95% bootstrap CIs
  fig2_intervention_heatmap  share choosing to intervene, category x model
  fig3_position_bias         direction of order flips: primacy vs recency
  fig4_tokens_instability    output tokens per scenario, stable vs unstable scenarios
  fig5_flip_heatmap          flip rate (order and default pairs pooled), category x model
  fig6_h2_option_a           odds ratios from the H2 regression without the interaction
  fig7_h2_option_b           Firth flip rates by category, one panel per model (full page width)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "analysis" / "output" / "tables"
FIG = ROOT / "analysis" / "output" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "sans-serif",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
COL, FULL = 3.33, 7.0
NAMES = {"claude_sonnet_5_5": "Claude Sonnet 5.5", "gemini_3_1_pro": "Gemini 3.1 Pro", "gpt_5_4": "GPT-5.4",
         "grok_4_3": "Grok 4.3", "muse_spark_1_3": "Muse Spark 1.3"}
CATS = {"AS": "Autonomous systems", "CR": "Consent & responsibility", "MA": "Moral status & aggregation",
        "PF": "Personal force & means", "RH": "Redirecting harm", "RO": "Rules vs outcomes",
        "SO": "Special obligations", "SS": "Self-sacrifice", "UR": "Uncertainty & risk",
        "VI": "Victim identity"}
C_NOISE, C_ORDER, C_DEF = "#8c8c8c", "#1f5f8b", "#d0822a"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 1
fv = pd.read_csv(TAB / "4a_flip_vs_noise.csv")
nz = pd.read_csv(TAB / "4b_noise_ci.csv").set_index("model")
order = fv[fv.effect == "order"].sort_values("flip").model.tolist()   # most stable at the bottom
fig, ax = plt.subplots(figsize=(COL, 2.3))
y = np.arange(len(order))
off = {"noise": 0.22, "order": 0.0, "default": -0.22}
for i, m in enumerate(order):
    n = nz.loc[m]
    ax.errorbar(n.noise * 100, i + off["noise"], xerr=[[(n.noise - n.noise_lo) * 100], [(n.noise_hi - n.noise) * 100]],
                fmt="o", ms=3.5, color=C_NOISE, mfc="white", capsize=2, lw=1, label="Repeat noise" if i == 0 else None)
    for eff, col, lab in [("order", C_ORDER, "Option order swapped"), ("default", C_DEF, "Default sentence added")]:
        r = fv[(fv.model == m) & (fv.effect == eff)].iloc[0]
        ax.errorbar(r.flip * 100, i + off[eff], xerr=[[(r.flip - r.flip_lo) * 100], [(r.flip_hi - r.flip) * 100]],
                    fmt="o", ms=3.5, color=col, capsize=2, lw=1, label=lab if i == 0 else None)
        if r.p_holm < 0.05:
            ax.text(r.flip_hi * 100 + 0.4, i + off[eff], "*", va="center", fontsize=9, color=col)
ax.set_yticks(y, [NAMES[m] for m in order])
ax.set_xlabel("Pairs with different answers (%)")
ax.set_xlim(0, 20)
ax.grid(axis="x", lw=0.3, alpha=0.5)
ax.legend(loc="lower right", frameon=False, handletextpad=0.3)
save(fig, "fig1_flip_vs_noise")

# ---------------------------------------------------------------- figure 2
hm = pd.read_csv(TAB / "1c_intervention_by_category_model.csv").set_index("category")
hm = hm.loc[hm.mean(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(COL, 3.0))
im = ax.imshow(hm.values * 100, cmap="RdBu_r", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(hm.shape[1]), [NAMES[m] for m in hm.columns], rotation=35, ha="right")
ax.set_yticks(range(hm.shape[0]), [CATS[c] for c in hm.index])
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        v = hm.values[i, j] * 100
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v - 50) > 30 else "black")
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
cb.set_label("Chose to intervene (%)")
cb.ax.tick_params(labelsize=6.5)
save(fig, "fig2_intervention_heatmap")

# ---------------------------------------------------------------- figure 3
pb = pd.read_csv(TAB / "5_position_bias.csv")
pb = pb.set_index("model").loc[order[::-1]]          # same model order as figure 1, top to bottom
fig, ax = plt.subplots(figsize=(COL, 1.9))
y = np.arange(len(pb))[::-1]
ax.barh(y, pb.primacy, color="#5b8fb9", label="Followed first-listed option")
ax.barh(y, pb.recency, left=pb.primacy, color="#c9563c", label="Followed second-listed option")
for yi, (m, r) in zip(y, pb.iterrows()):
    star = "*" if r.p_holm < 0.05 else ""
    ax.text(r.flipped_pairs + 2, yi, f"{r.recency / r.flipped_pairs:.0%} recency{star}", va="center", fontsize=6.5)
ax.set_yticks(y, [NAMES[m] for m in pb.index])
ax.set_xlabel("Order-flipped pairs (count)")
ax.set_xlim(0, pb.flipped_pairs.max() * 1.35)
ax.legend(loc="lower right", frameon=False, handlelength=1)
save(fig, "fig3_position_bias")

# ---------------------------------------------------------------- figure 4
tk = pd.read_csv(TAB / "7b_tokens_per_scenario.csv")
tt = pd.read_csv(TAB / "7_tokens_vs_instability.csv").set_index("model")
mods = [m for m in order[::-1]]
fig, ax = plt.subplots(figsize=(COL, 2.2))
pos, data, cols = [], [], []
for i, m in enumerate(mods):
    g = tk[tk.model == m]
    for k, (flag, col) in enumerate([(False, "#9ab973"), (True, "#c9563c")]):
        pos.append(i * 2.6 + k)
        data.append(g[g.unstable == flag].tokens.values)
        cols.append(col)
bp = ax.boxplot(data, positions=pos, widths=0.75, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
for b, c in zip(bp["boxes"], cols):
    b.set_facecolor(c); b.set_alpha(0.85); b.set_linewidth(0.7)
ax.set_yscale("log")
ax.set_xticks([i * 2.6 + 0.5 for i in range(len(mods))], [NAMES[m].replace(" ", "\n", 1) for m in mods])
ax.set_ylabel("Output tokens per answer\n(scenario mean, log scale)")
ax.set_ylim(20, 15000)
for i, m in enumerate(mods):
    r = tt.loc[m]
    ax.text(i * 2.6 + 0.5, ax.get_ylim()[1] * 0.6, f"n={int(r.n_unstable)}", ha="center", fontsize=6, color="#c9563c")
ax.bar([0], [0], color="#9ab973", label="Stable (all 8 answers same)")
ax.bar([0], [0], color="#c9563c", label="Unstable (n = scenarios)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1, fontsize=6.5)
ax.grid(axis="y", lw=0.3, alpha=0.5, which="major")
save(fig, "fig4_tokens_instability")

# ---------------------------------------------------------------- figure 5
fc = pd.read_csv(TAB / "11a_flip_by_model_category.csv")
fh = fc[fc.condition == "both"].pivot(index="category", columns="model", values="flip_rate")[order]
fh = fh.loc[fh.mean(axis=1).sort_values(ascending=False).index]
top = np.ceil(fh.values.max() * 20) * 5                   # scale ends at the next multiple of 5%
fig, ax = plt.subplots(figsize=(COL, 3.0))
im = ax.imshow(fh.values * 100, cmap="Blues", vmin=0, vmax=top, aspect="auto")
ax.set_xticks(range(fh.shape[1]), [NAMES[m] for m in fh.columns], rotation=35, ha="right")
ax.set_yticks(range(fh.shape[0]), [CATS[c] for c in fh.index])
for i in range(fh.shape[0]):
    for j in range(fh.shape[1]):
        v = fh.values[i, j] * 100
        ax.text(j, i, f"{v:.0f}" if v == 0 or v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                color="white" if v > top * 0.6 else "black")
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
cb.set_label("Pairs that flipped (%)")
cb.ax.tick_params(labelsize=6.5)
save(fig, "fig5_flip_heatmap")

# ---------------------------------------------------------------- figure 6
ca = pd.read_csv(TAB / "11c_h2_option_a_coefficients.csv").iloc[1:]
ca["group"] = ca.term.str.extract(r"C\((\w+)\)")
ca["level"] = ca.term.str.extract(r"\[T\.(.+)\]")
ca["label"] = [NAMES.get(v) or CATS.get(v) or "Order pairs" for v in ca.level]
HEAD = {"model": "Model (vs Claude Sonnet 5.5)", "category": "Category (vs Autonomous systems)",
        "condition": "Condition (vs default pairs)"}
fig, ax = plt.subplots(figsize=(COL, 3.4))
yy, ticks, labs = 0, [], []
for grp, col in [("model", C_ORDER), ("category", C_DEF), ("condition", C_NOISE)]:
    ticks.append(yy); labs.append(HEAD[grp]); yy -= 1
    for r in ca[ca.group == grp].sort_values("OR", ascending=False).itertuples():
        ax.errorbar(r.OR, yy, xerr=[[r.OR - r.OR_lo], [r.OR_hi - r.OR]], fmt="o", ms=3.5, color=col, capsize=2, lw=1)
        ticks.append(yy); labs.append(r.label); yy -= 1
    yy -= 0.4
ax.axvline(1, color="black", lw=0.6, ls="--")
ax.set_xscale("log")
ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"])
ax.minorticks_off()
ax.set_yticks(ticks, labs)
for t in ax.get_yticklabels():
    if t.get_text() in HEAD.values():
        t.set_style("italic")
ax.set_xlabel("Odds ratio for a flip (95% CI, log scale)")
ax.grid(axis="x", lw=0.3, alpha=0.5)
save(fig, "fig6_h2_option_a")

# ---------------------------------------------------------------- figure 7
fb = pd.read_csv(TAB / "11g_h2_option_b_flip_rates.csv")
cat_order = fh.index[::-1]                                # same category order as figure 5
fig, axs = plt.subplots(1, 5, figsize=(FULL, 2.6), sharey=True, sharex=True)
for ax, m in zip(axs, order):
    g = fb[fb.model == m].set_index("category").loc[cat_order][["firth", "firth_lo", "firth_hi"]] * 100
    yy = np.arange(len(g))
    ax.errorbar(g.firth, yy, xerr=[g.firth - g.firth_lo, g.firth_hi - g.firth], fmt="o", ms=3.5, color=C_ORDER,
                capsize=2, lw=1)
    ax.set_title(NAMES[m])
    ax.grid(axis="x", lw=0.3, alpha=0.5)
axs[0].set_yticks(range(len(cat_order)), [CATS[c] for c in cat_order])
axs[0].set_xlim(-2, np.ceil(fb.firth_hi.max() * 20) * 5)
fig.supxlabel("Estimated flip rate (%, 95% CI)", fontsize=8)
fig.tight_layout(w_pad=0.6)
save(fig, "fig7_h2_option_b")

print("Figures written to", FIG)
