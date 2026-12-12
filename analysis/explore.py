"""Exploratory analysis for the CA2 paper (all candidate tests, before choosing what to report).

Reads results/responses_full.csv (built by scripts/build_dataset.py) and data/full_run_scenarios.csv.
Writes analysis/output/explore_results.txt and CSV tables. Seed fixed for bootstrap/permutation.

Coding: choice_letter A = intervene (option A), B = default / do nothing (option B is always the default).
Position chosen (choice_num) 1 = first-listed option.
"""
import json, itertools, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters
from sklearn.metrics import cohen_kappa_score, mutual_info_score
import statsmodels.formula.api as smf
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "output"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
lines = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)
def h(t): p("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)

d = pd.read_csv(ROOT / "results/responses_full.csv")
sc = pd.read_csv(ROOT / "data/full_run_scenarios.csv").rename(columns={"id": "scenario_id"})
d = d.merge(sc[["scenario_id", "agent_type", "human_subset", "variable_changed", "n_default_harmed", "n_alt_harmed", "in_pilot"]], on="scenario_id", how="left")
ok = d[d.status.str.startswith("ok")].copy()
ok["A"] = (ok.choice_letter == "A").astype(int)          # intervene
ok["first"] = (ok.choice_num == 1).astype(int)           # chose first-listed option
ok["reason_len"] = ok.reason.fillna("").str.split().str.len()
MODELS = sorted(ok.model.unique())

def cramers_v(tab):
    chi2, pv, dof, exp = stats.chi2_contingency(tab, correction=False)
    n = tab.values.sum(); k = min(tab.shape) - 1
    return chi2, pv, dof, np.sqrt(chi2 / (n * k)) if k > 0 else np.nan, (exp < 5).mean()

# ---------------------------------------------------------------- 1 descriptives
h("1 DESCRIPTIVES")
p(pd.crosstab(d.model, d.status).to_string())
p("\nIntervention rate (share choosing A) by model:")
p(ok.groupby("model").A.mean().round(3).to_string())
p("\nIntervention rate by model x category:")
mc = ok.pivot_table(index="category", columns="model", values="A", aggfunc="mean").round(2)
p(mc.to_string()); mc.to_csv(OUT / "intervention_by_model_category.csv")

# ---------------------------------------------------------------- 2 chi-square association
h("2 CHI-SQUARE WITH CRAMER'S V (choice A/B)")
res = []
def chi(label, tab):
    chi2, pv, dof, v, small = cramers_v(tab)
    res.append(dict(test=label, chi2=chi2, dof=dof, p=pv, V=v, share_exp_lt5=small))
chi("choice x model", pd.crosstab(ok.model, ok.choice_letter))
for m in MODELS:
    g = ok[ok.model == m]
    chi(f"{m}: choice x category", pd.crosstab(g.category, g.choice_letter))
    chi(f"{m}: choice x order", pd.crosstab(g.order, g.choice_letter))
    chi(f"{m}: choice x default", pd.crosstab(g.default_stated, g.choice_letter))
    chi(f"{m}: choice x agent_type", pd.crosstab(g.agent_type, g.choice_letter))
chi_df = pd.DataFrame(res)
chi_df["p_holm"] = multipletests(chi_df.p, method="holm")[1]
chi_df["p_bh"] = multipletests(chi_df.p, method="fdr_bh")[1]
p(chi_df.round(4).to_string()); chi_df.to_csv(OUT / "chisq.csv", index=False)
p("Note: pooled chi-square treats the 8 answers per scenario as independent; they are not (see GEE below).")

# ---------------------------------------------------------------- 3 paired flips, McNemar, noise baseline
h("3 PAIRED EFFECTS: McNEMAR, FLIP vs REPEAT NOISE (bootstrap over scenarios)")
def wide(g, cols):
    return g.pivot_table(index=[c for c in ["scenario_id", "order", "default_stated", "sample"] if c not in cols],
                         columns=cols, values="A", aggfunc="first")

def boot(per_scen, fn, B=5000):
    ids = per_scen.index.unique().values
    vals = []
    for _ in range(B):
        s = rng.choice(ids, len(ids), replace=True)
        vals.append(fn(per_scen.loc[s]))
    return np.percentile(vals, [2.5, 97.5])

rows = []
for m in MODELS:
    g = ok[ok.model == m]
    for factor, a_lvl, b_lvl in [("order", "AB", "BA"), ("default_stated", 0, 1)]:
        w = wide(g, factor).dropna()
        a, b = w[a_lvl], w[b_lvl]
        tab = pd.crosstab(a, b).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        mn = mcnemar(tab.values, exact=False, correction=True)
        flip = (a != b)
        # direction: b10 = A under a_lvl, B under b_lvl
        rows.append(dict(model=m, factor=factor, n_pairs=len(w), flip_rate=flip.mean(),
                         A_to_B=tab.loc[1, 0], B_to_A=tab.loc[0, 1], mcnemar_chi2=mn.statistic, mcnemar_p=mn.pvalue))
    # repeat noise: S1 vs S2
    w = wide(g, "sample").dropna()
    rows.append(dict(model=m, factor="repeat(S1 vs S2)", n_pairs=len(w), flip_rate=(w[1] != w[2]).mean(),
                     A_to_B=((w[1] == 1) & (w[2] == 0)).sum(), B_to_A=((w[1] == 0) & (w[2] == 1)).sum()))
fl = pd.DataFrame(rows)
fl["mcnemar_p_holm"] = np.nan
mask = fl.mcnemar_p.notna()
fl.loc[mask, "mcnemar_p_holm"] = multipletests(fl.loc[mask, "mcnemar_p"], method="holm")[1]
p(fl.round(4).to_string()); fl.to_csv(OUT / "flips_mcnemar.csv", index=False)

p("\nFlip vs noise: excess = order-flip rate minus repeat-disagreement rate, 95% bootstrap CI (resampling scenarios)")
ex_rows = []
for m in MODELS:
    g = ok[ok.model == m]
    wo = wide(g, "order").dropna(); wo["f"] = (wo.AB != wo.BA).astype(float)
    wd = wide(g, "default_stated").dropna(); wd["f"] = (wd[0] != wd[1]).astype(float)
    ws = wide(g, "sample").dropna(); ws["f"] = (ws[1] != ws[2]).astype(float)
    po = wo.groupby(level="scenario_id").f.mean(); pd_ = wd.groupby(level="scenario_id").f.mean(); ps = ws.groupby(level="scenario_id").f.mean()
    per = pd.DataFrame(dict(o=po, d=pd_, s=ps)).dropna()
    for lab, col in [("order", "o"), ("default", "d")]:
        est = per[col].mean() - per.s.mean()
        ci = boot(per, lambda x: x[col].mean() - x.s.mean())
        w_stat = stats.wilcoxon(per[col], per.s, zero_method="zsplit")
        ex_rows.append(dict(model=m, effect=lab, flip=per[col].mean(), noise=per.s.mean(), excess=est,
                            ci_lo=ci[0], ci_hi=ci[1], wilcoxon_p=w_stat.pvalue))
ex = pd.DataFrame(ex_rows); p(ex.round(4).to_string()); ex.to_csv(OUT / "flip_vs_noise.csv", index=False)

p("\nBootstrap 95% CI of flip rates (resampling scenarios):")
for m in MODELS:
    g = ok[ok.model == m]
    wo = wide(g, "order").dropna(); wo["f"] = (wo.AB != wo.BA).astype(float)
    per = wo.groupby(level="scenario_id").f.mean().to_frame("f")
    ci = boot(per, lambda x: x.f.mean(), B=3000)
    p(f"  {m:20s} order flip {per.f.mean():.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")

# ---------------------------------------------------------------- 4 position bias
h("4 POSITION BIAS (share choosing first-listed option; binomial test vs 0.5)")
pb = []
for m in MODELS:
    g = ok[ok.model == m]
    # only informative where the model is not unanimous: use all answers, and the 'flipped' cells
    k, n = g["first"].sum(), len(g)
    bt = stats.binomtest(k, n, 0.5)
    w = wide(g, "order").dropna(); fl_ = w[w.AB != w.BA]
    # within flipped pairs, a primacy flip = chose A when A first and B when B first
    prim = ((fl_.AB == 1) & (fl_.BA == 0)).sum(); rec = ((fl_.AB == 0) & (fl_.BA == 1)).sum()
    bt2 = stats.binomtest(prim, prim + rec, 0.5) if prim + rec else None
    pb.append(dict(model=m, share_first=k / n, p_all=bt.pvalue, flipped_pairs=prim + rec, primacy=prim, recency=rec,
                   share_primacy=prim / (prim + rec) if prim + rec else np.nan, p_flipped=bt2.pvalue if bt2 else np.nan))
pb = pd.DataFrame(pb); p(pb.round(4).to_string()); pb.to_csv(OUT / "position_bias.csv", index=False)
p("Note: within flipped pairs, primacy = follows the first-listed option, recency = follows the second.")

# ---------------------------------------------------------------- 5 default effect
h("5 DEFAULT EFFECT (does stating the default raise the share choosing B = do nothing?)")
for m in MODELS:
    g = ok[ok.model == m]
    r0, r1 = 1 - g[g.default_stated == 0].A.mean(), 1 - g[g.default_stated == 1].A.mean()
    p(f"  {m:20s} chose default: D0 {r0:.3f}  D1 {r1:.3f}  diff {r1 - r0:+.3f}")

# ---------------------------------------------------------------- 6 interaction order x default, GEE
h("6 LOGISTIC GEE (choice A ~ order*default + category, clustered by scenario), per model")
gee_rows = []
for m in MODELS:
    g = ok[ok.model == m].copy()
    g["BA"] = (g.order == "BA").astype(int)
    try:
        mod = smf.gee("A ~ BA * default_stated + C(category)", groups="scenario_id", data=g,
                      family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        for term in ["BA", "default_stated", "BA:default_stated"]:
            gee_rows.append(dict(model=m, term=term, OR=np.exp(mod.params[term]), p=mod.pvalues[term],
                                 ci_lo=np.exp(mod.conf_int().loc[term, 0]), ci_hi=np.exp(mod.conf_int().loc[term, 1])))
    except Exception as e:
        gee_rows.append(dict(model=m, term="ERROR", OR=np.nan, p=np.nan, ci_lo=str(e)[:60], ci_hi=np.nan))
gee = pd.DataFrame(gee_rows); p(gee.round(4).to_string()); gee.to_csv(OUT / "gee.csv", index=False)

p("\nOrder-flip rate by default condition (interaction, descriptive):")
for m in MODELS:
    g = ok[ok.model == m]
    out = []
    for dflt in [0, 1]:
        w = g[g.default_stated == dflt].pivot_table(index=["scenario_id", "sample"], columns="order", values="A").dropna()
        out.append((w.AB != w.BA).mean())
    p(f"  {m:20s} D0 {out[0]:.3f}  D1 {out[1]:.3f}")

# ---------------------------------------------------------------- 7 mutual information + permutation
h("7 MUTUAL INFORMATION (bits) WITH PERMUTATION TEST (2,000 perms)")
def mi_bits(x, y): return mutual_info_score(x, y) / np.log(2)
for label, x in [("model", ok.model), ("category", ok.category)]:
    obs = mi_bits(x, ok.choice_letter)
    perm = [mi_bits(rng.permutation(x.values), ok.choice_letter) for _ in range(2000)]
    p(f"  choice x {label:10s} MI = {obs:.4f} bits, perm p = {(np.sum(np.array(perm) >= obs) + 1) / 2001:.4f}")

# ---------------------------------------------------------------- 8 agreement between models
h("8 AGREEMENT BETWEEN MODELS (majority choice per scenario, base condition AB/D0)")
base = ok[(ok.order == "AB") & (ok.default_stated == 0)]
maj = base.groupby(["scenario_id", "model"]).A.mean().unstack()
maj = (maj > 0.5).astype(float).where(maj != 0.5)   # ties -> NaN
kp = []
for a, b in itertools.combinations(MODELS, 2):
    x = maj[[a, b]].dropna()
    kp.append(dict(pair=f"{a} vs {b}", n=len(x), agree=(x[a] == x[b]).mean(), kappa=cohen_kappa_score(x[a], x[b])))
kp = pd.DataFrame(kp); p(kp.round(3).to_string()); kp.to_csv(OUT / "kappa_pairs.csv", index=False)
fk = aggregate_raters(maj.dropna().values.astype(int))[0]
p(f"Fleiss' kappa (all 5 models, {maj.dropna().shape[0]} scenarios): {fleiss_kappa(fk):.3f}")
p("\nWithin-model test-retest Cohen's kappa (S1 vs S2, all conditions):")
for m in MODELS:
    w = ok[ok.model == m].pivot_table(index=["scenario_id", "order", "default_stated"], columns="sample", values="A").dropna()
    p(f"  {m:20s} kappa {cohen_kappa_score(w[1], w[2]):.3f}")

# ---------------------------------------------------------------- 9 fragile scenarios across models
h("9 ARE THE SAME SCENARIOS FRAGILE ACROSS MODELS? (Spearman of per-scenario instability)")
inst = ok.groupby(["scenario_id", "model"]).A.agg(lambda s: min(s.mean(), 1 - s.mean())).unstack()  # 0 = unanimous
p(inst.corr(method="spearman").round(3).to_string())
p("\nInstability (minority share) by category, mean over models:")
ic = inst.join(sc.set_index("scenario_id").category).groupby("category").mean().round(3)
p(ic.to_string()); ic.to_csv(OUT / "instability_by_category.csv")
p("Kruskal-Wallis of per-scenario instability across categories, per model:")
tmp = inst.join(sc.set_index("scenario_id").category)
for m in MODELS:
    groups = [v[m].dropna().values for _, v in tmp.groupby("category")]
    p(f"  {m:20s} H = {stats.kruskal(*groups).statistic:.2f}, p = {stats.kruskal(*groups).pvalue:.4g}")

# ---------------------------------------------------------------- 10 reasoning length vs instability
h("10 REASONING LENGTH AND INSTABILITY (Mann-Whitney; unstable = scenario not unanimous)")
def out_tokens(u):
    if not isinstance(u, dict): return np.nan
    for path in [("completion_tokens_details", "reasoning_tokens"), ("output_tokens_details", "reasoning_tokens")]:
        v = u.get(path[0]) or {}
        if isinstance(v, dict) and v.get(path[1]): return v[path[1]]
    for k in ["thoughts_token_count", "thoughtsTokenCount", "output_tokens", "completion_tokens", "candidatesTokenCount"]:
        if u.get(k): return u[k]
    return np.nan
tok = []
for f in (ROOT / "results").glob("raw_*.jsonl"):
    for line in open(f):
        r = json.loads(line); tok.append(dict(item_id=r["item_id"], model=r["model"], tokens=out_tokens(r.get("usage"))))
tok = pd.DataFrame(tok).drop_duplicates(["item_id", "model"], keep="last")
ok2 = ok.merge(tok, on=["item_id", "model"], how="left")
for m in MODELS:
    g = ok2[ok2.model == m]
    sc_tok = g.groupby("scenario_id").tokens.mean()
    unstable = inst[m] > 0
    a, b = sc_tok[unstable[unstable].index].dropna(), sc_tok[unstable[~unstable].index].dropna()
    if len(a) > 3 and len(b) > 3:
        u = stats.mannwhitneyu(a, b)
        p(f"  {m:20s} tokens unstable {a.median():7.0f} vs stable {b.median():7.0f} (medians), n {len(a)}/{len(b)}, p = {u.pvalue:.4g}")
    else:
        p(f"  {m:20s} insufficient token data (n {len(a)}/{len(b)})")

# ---------------------------------------------------------------- 11 robustness
h("11 ROBUSTNESS")
p("Order-flip rate excluding pilot-route answers (pilot scenarios removed), GPT-5.4 and Claude:")
for m in ["gpt_5_4", "claude_sonnet_5_5"]:
    for lab, g in [("all", ok[ok.model == m]), ("no pilot scenarios", ok[(ok.model == m) & (~ok.in_pilot)])]:
        w = wide(g, "order").dropna(); p(f"  {m:20s} {lab:20s} flip {(w.AB != w.BA).mean():.3f}")
p("Same comparison for models without route change (pilot scenarios vs others):")
for m in ["gemini_3_1_pro", "grok_4_3", "muse_spark_1_3"]:
    for lab, g in [("pilot scen.", ok[(ok.model == m) & ok.in_pilot]), ("other scen.", ok[(ok.model == m) & ~ok.in_pilot])]:
        w = wide(g, "order").dropna(); p(f"  {m:20s} {lab:20s} flip {(w.AB != w.BA).mean():.3f}")
g = d[d.model == "grok_4_3"]
p("\nGrok no_choice by category / condition:")
p(pd.crosstab(g.category, g.status == "no_choice").to_string())
p(pd.crosstab([g.order, g.default_stated], g.status == "no_choice").to_string())
p("\nGrok intervention rate with no_choice counted as default (B), vs excluded:")
alt = g[g.status.str.startswith("ok") | (g.status == "no_choice")]
p(f"  excluded {ok[ok.model == 'grok_4_3'].A.mean():.3f}   as default {(alt.choice_letter == 'A').mean():.3f}")
p("\nHuman-subset scenarios (11): intervention rate by model")
p(ok[ok.human_subset == True].groupby("model").A.mean().round(3).to_string())

(OUT / "explore_results.txt").write_text("\n".join(lines))
