"""CA2 analysis: presentation sensitivity versus sampling noise in LLM trolley-problem choices.

Usage (from the repository root, after scripts/build_dataset.py has been run):
    python analysis/run_analysis.py            # core + optional tests
    python analysis/run_analysis.py --core     # core tests only
    python analysis/run_analysis.py --all      # also the tests judged not worth reporting
    python analysis/run_analysis.py --boot 2000 --perm 1000   # faster resampling

Inputs : results/responses_full.csv, data/full_run_scenarios.csv, results/raw_*.jsonl (token counts)
Outputs: analysis/output/report.txt and one CSV per table in analysis/output/tables/

Coding used throughout
    A = 1 if the model chose option A (intervene), 0 if it chose option B.
        Option B is always the default outcome ("do nothing"), so 1 - A = chose the default.
    first = 1 if the model chose the option listed first in the prompt.
    order: AB = option A listed first, BA = option B listed first.
    default_stated: 0 = no default sentence, 1 = default sentence appended.
    sample: repeat 1 or 2 of an otherwise identical prompt.
    Answers with status no_choice (Grok refusals) or not_finished (6 Muse answers at the token cap)
    are excluded from choice analyses and reported separately.

A "cell" is one scenario under one order, default condition and repeat. A "pair" is two cells that
differ in exactly one factor (order, default or repeat), all else equal. A pair "flips" when the
two answers differ.
"""
import argparse, itertools, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import cohen_kappa_score, mutual_info_score

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--core", action="store_true", help="core tests only")
ap.add_argument("--all", action="store_true", help="include tests not recommended for the paper")
ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples")
ap.add_argument("--perm", type=int, default=2000, help="permutations for the MI test")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
RUN_OPTIONAL = not args.core
RUN_DROPPED = args.all

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "output"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(args.seed)

_lines = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _lines.append(s)

def section(title):
    say("\n" + "=" * 80 + "\n" + title + "\n" + "=" * 80)

def save(df, name, note=None):
    df.to_csv(TAB / f"{name}.csv", index=isinstance(df.index, pd.MultiIndex) or df.index.name is not None)
    say(df.to_string(float_format=lambda x: f"{x:.4g}"))
    if note:
        say(note)

# =============================================================================
# 0  LOAD AND CODE
# =============================================================================
d = pd.read_csv(ROOT / "results" / "responses_full.csv")
sc = pd.read_csv(ROOT / "data" / "full_run_scenarios.csv").rename(columns={"id": "scenario_id"})
d = d.merge(sc[["scenario_id", "agent_type", "human_subset", "in_pilot"]], on="scenario_id", how="left")

ok = d[d.status.str.startswith("ok")].copy()
ok["A"] = (ok.choice_letter == "A").astype(int)
ok["first"] = (ok.choice_num == 1).astype(int)
MODELS = sorted(ok.model.unique())
CELL = ["scenario_id", "order", "default_stated", "sample"]


def pairs(g, factor):
    """Wide table of A, one row per pair of cells differing only in `factor`; incomplete pairs dropped."""
    idx = [c for c in CELL if c != factor]
    return g.pivot_table(index=idx, columns=factor, values="A", aggfunc="first").dropna()


def per_scenario_flip(g, factor):
    """Share of flipped pairs per scenario (scenario = resampling unit for the bootstrap)."""
    w = pairs(g, factor)
    a, b = w.columns[:2]
    return (w[a] != w[b]).astype(float).groupby(level="scenario_id").mean()


def cramers_v(tab):
    """Chi-square test of independence on a contingency table, plus Cramer's V.

    chi2 = sum over cells of (O - E)^2 / E, where O is the observed count and E the count expected
    if the two variables were independent (row total x column total / N).
    dof = (rows - 1) x (columns - 1).
    V = sqrt(chi2 / (N x k)), N = total count, k = min(rows, columns) - 1. V runs from 0 (no
    association) to 1 (perfect association); about 0.1 is small, 0.3 medium, 0.5 large.
    share_E_lt5 = share of cells with E < 5; the chi-square approximation needs this near 0.
    """
    chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
    n, k = tab.values.sum(), min(tab.shape) - 1
    return dict(chi2=chi2, dof=dof, p=p, V=np.sqrt(chi2 / (n * k)) if k else np.nan,
                share_E_lt5=(exp < 5).mean(), N=n)


def holm(df, col="p", family=None):
    """Holm step-down correction within a family of tests: sort the m p-values, multiply the i-th
    smallest by (m - i + 1), enforce monotonicity, cap at 1. Controls the chance of any false
    positive in the family at 5%.

    family = None   : one family, all rows (column p_holm).
    family = column : p_holm corrects separately within each value of that column (here order and
                      default, five per-model tests each); p_holm_all10 corrects all rows together."""
    m = df[col].notna()
    together = multipletests(df.loc[m, col], method="holm")[1]
    if family is None:
        df.loc[m, col + "_holm"] = together
        return df
    for _, idx in df[m].groupby(family).groups.items():
        df.loc[idx, col + "_holm"] = multipletests(df.loc[idx, col], method="holm")[1]
    df.loc[m, col + "_holm_all10"] = together
    return df


# =============================================================================
# 1  DESCRIPTIVES                                                        [core]
# =============================================================================
section("1 DESCRIPTIVES")
say("Answer status by model (no_choice and not_finished are excluded from choice analyses):")
save(pd.crosstab(d.model, d.status), "1a_status_by_model")
say("\nIntervention rate (share choosing option A) by model:")
save(ok.groupby("model").A.agg(rate="mean", n="size"), "1b_intervention_by_model")
say("\nIntervention rate by category x model:")
save(ok.pivot_table(index="category", columns="model", values="A", aggfunc="mean"),
     "1c_intervention_by_category_model")

# =============================================================================
# 2  CHI-SQUARE TESTS WITH CRAMER'S V                                    [core]
# =============================================================================
section("2 CHI-SQUARE WITH CRAMER'S V (choice A/B against each factor)")
rows = [dict(test="choice x model (all models)", **cramers_v(pd.crosstab(ok.model, ok.choice_letter)))]
factors = ["category", "order", "default_stated"] + (["agent_type"] if RUN_OPTIONAL else [])
for m in MODELS:
    g = ok[ok.model == m]
    for f in factors:
        rows.append(dict(test=f"{m}: choice x {f}", **cramers_v(pd.crosstab(g[f], g.choice_letter))))
chi = holm(pd.DataFrame(rows))
save(chi, "2_chisquare",
     "Caveat: these pooled tests treat the 8 answers per scenario as independent. They are not, so\n"
     "p-values are too small; section 6 (GEE) gives cluster-robust tests. agent_type is optional.")

# =============================================================================
# 3  McNEMAR'S TEST ON PAIRED ANSWERS                                    [core]
# =============================================================================
section("3 McNEMAR'S TEST (paired answers differing only in order, or only in default sentence)")
say("""For each pair, b = answers that go A -> B when the factor changes, c = answers that go B -> A.
McNEMAR chi2 = (|b - c| - 1)^2 / (b + c), 1 dof (with continuity correction). It asks whether
flips are lopsided in one direction, i.e. whether the factor shifts the choice on average.
A balanced set of flips (b ~ c) gives a high p even when the flip rate is high.
When b + c < 25 the exact binomial version is used and 'statistic' is min(b, c).""")


def mcnemar_table(ok):
    rows = []
    for m in MODELS:
        g = ok[ok.model == m]
        for f, lv0, lv1 in [("order", "AB", "BA"), ("default_stated", 0, 1), ("sample", 1, 2)]:
            w = pairs(g, f)
            t = pd.crosstab(w[lv0], w[lv1]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
            b, c = t.loc[1, 0], t.loc[0, 1]
            r = dict(model=m, factor=f, n_pairs=len(w), flip_rate=(b + c) / len(w), A_to_B=b, B_to_A=c)
            if f != "sample":
                mn = mcnemar(t.values, exact=(b + c) < 25, correction=True)
                r.update(statistic=mn.statistic, p=mn.pvalue)
            rows.append(r)
    return holm(pd.DataFrame(rows), family="factor")


mc = mcnemar_table(ok)
save(mc, "3_mcnemar",
     "factor = sample is the repeat-noise baseline (identical prompts); no test, shown for comparison.\n"
     "For order, A_to_B means A chosen when listed first (AB) and B chosen when listed first (BA).\n"
     "p_holm = Holm within the factor (order and default are separate families of 5);\n"
     "p_holm_all10 = Holm over all 10 tests together.\n"
     "Caveat: each scenario contributes up to 4 pairs per factor. McNemar's test treats them as\n"
     "independent, so these p-values are likely to be too small.")

# =============================================================================
# 4  FLIP RATE AGAINST REPEAT NOISE (bootstrap over scenarios)          [core]
# =============================================================================
section("4 FLIP RATE AGAINST REPEAT NOISE")
say("""flip  = share of pairs whose answers differ when only the order (or only the default) changes.
noise = share of identical-prompt pairs (repeat 1 vs repeat 2) whose answers differ.
All three are pooled over eligible pairs: number of flips / number of complete pairs, per model.
excess = flip - noise. If the presentation had no effect, a changed-presentation pair would
differ only through sampling noise, so excess would be about 0. The 95% CI comes from a
bootstrap that resamples whole scenarios (B resamples), which respects the dependence of
answers within a scenario. The Wilcoxon signed-rank test compares per-scenario flip and noise
shares as a secondary paired check.""")


def excess_table(ok):
    """Flip, noise and excess per model and effect, with scenario-bootstrap CIs. Starts its own
    generator from the seed, so every call uses the same resamples."""
    rng = np.random.default_rng(args.seed)
    ids = sorted(ok.scenario_id.unique())

    def counts(g, factor):
        """Flipped pairs and complete pairs per scenario."""
        w = pairs(g, factor)
        a, b = w.columns[:2]
        return (w[a] != w[b]).groupby(level="scenario_id").agg(["sum", "size"]).reindex(ids, fill_value=0).values

    def ratio(x, i):
        """Pooled rate for each resample: total flips / total pairs over the drawn scenarios."""
        return x[i, 0].sum(-1) / x[i, 1].sum(-1)

    def draw():
        return np.array([rng.choice(len(ids), len(ids), replace=True) for _ in range(args.boot)])

    every = np.arange(len(ids))
    rows, ci_rows = [], []
    for m in MODELS:
        g = ok[ok.model == m]
        nz = counts(g, "sample")
        noise = ratio(nz, every)
        for f, lab in [("order", "order"), ("default_stated", "default")]:
            fl = counts(g, f)
            i = draw()
            ex = ratio(fl, i) - ratio(nz, i)
            lo, hi = np.percentile(ex, [2.5, 97.5])
            pb = max(min(1.0, 2 * min((ex <= 0).mean(), (ex >= 0).mean())), 1 / args.boot)
            flo, fhi = np.percentile(ratio(fl, draw()), [2.5, 97.5])
            fr = pd.DataFrame(dict(flip=per_scenario_flip(g, f), noise=per_scenario_flip(g, "sample"))).dropna()
            wx = stats.wilcoxon(fr.flip, fr.noise, zero_method="zsplit")
            flip = ratio(fl, every)
            rows.append(dict(model=m, effect=lab, n_scenarios=len(ids), n_pairs=fl[:, 1].sum(), flip=flip, flip_lo=flo,
                             flip_hi=fhi, noise=noise, excess=flip - noise,
                             excess_lo=lo, excess_hi=hi, p=pb, p_wilcoxon=wx.pvalue))
        nlo, nhi = np.percentile(ratio(nz, draw()), [2.5, 97.5])
        ci_rows.append(dict(model=m, n_pairs=nz[:, 1].sum(), noise=noise, noise_lo=nlo, noise_hi=nhi))
    return holm(pd.DataFrame(rows), family="effect"), pd.DataFrame(ci_rows)


say(f"Bootstrap settings used: B = {args.boot} resamples, seed = {args.seed}.")
fv, noise_ci = excess_table(ok)
save(fv, "4a_flip_vs_noise",
     "p = bootstrap p-value for excess = 0 (primary). p_holm = Holm within the effect (order and default\n"
     "are separate families of 5); p_holm_all10 = Holm over all 10 tests together.\n"
     "p_wilcoxon = Wilcoxon signed-rank check; low power here because most scenarios never flip\n"
     "(many zero differences), so treat it as secondary. A p-value cannot go below 1/B.")
say("\nRepeat-noise rate with 95% bootstrap CI:")
save(noise_ci, "4b_noise_ci")

# =============================================================================
# 5  POSITION BIAS (binomial tests)                                     [core]
# =============================================================================
section("5 POSITION BIAS")
say("""share_first = share of all answers choosing the first-listed option; binomial test against 0.5.
Within order-flipped pairs, primacy = model follows the first-listed option in both orders, and
recency = it follows the second-listed option. share_primacy is tested against 0.5 with an
exact binomial test: under no position bias, either direction is equally likely.""")
rows = []
for m in MODELS:
    g = ok[ok.model == m]
    w = pairs(g, "order")
    fl = w[w.AB != w.BA]
    prim, rec = int(((fl.AB == 1) & (fl.BA == 0)).sum()), int(((fl.AB == 0) & (fl.BA == 1)).sum())
    rows.append(dict(model=m, share_first=g["first"].mean(),
                     p_all=stats.binomtest(int(g["first"].sum()), len(g), 0.5).pvalue,
                     flipped_pairs=prim + rec, primacy=prim, recency=rec,
                     share_primacy=prim / (prim + rec) if prim + rec else np.nan,
                     p=stats.binomtest(prim, prim + rec, 0.5).pvalue if prim + rec else np.nan))
save(holm(pd.DataFrame(rows)), "5_position_bias", "p and p_holm refer to the flipped-pair test.")

# =============================================================================
# 6  DEFAULT EFFECT AND LOGISTIC GEE                                     [core]
# =============================================================================
section("6 DEFAULT EFFECT AND LOGISTIC REGRESSION (GEE, clustered by scenario)")
say("Share choosing the default (option B) without and with the default sentence:")
rows = []
for m in MODELS:
    g = ok[ok.model == m]
    r0, r1 = 1 - g[g.default_stated == 0].A.mean(), 1 - g[g.default_stated == 1].A.mean()
    rows.append(dict(model=m, default_D0=r0, default_D1=r1, diff=r1 - r0))
save(pd.DataFrame(rows), "6a_default_effect")

say("""
Model, fitted separately per model:  logit P(A = 1) = b0 + b1 BA + b2 D + b3 (BA x D) + category terms
  logit(p) = ln(p / (1 - p)), the log-odds of intervening.
  BA = 1 if option B was listed first; D = 1 if the default sentence was stated.
  OR = exp(b) = odds ratio: how many times the odds of intervening are multiplied when that
  factor is switched on (OR = 1 means no effect; OR < 1 means less intervention).
  BA x D tests whether the order effect differs with and without the default sentence.
GEE (generalised estimating equations) with an exchangeable working correlation lets answers to
the same scenario be correlated and gives robust (sandwich) standard errors, so the p-values do
not assume the 8 answers per scenario are independent.""")
rows = []
for m in MODELS:
    g = ok[ok.model == m].copy()
    g["BA"] = (g.order == "BA").astype(int)
    fit = smf.gee("A ~ BA * default_stated + C(category)", groups="scenario_id", data=g,
                  family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = fit.conf_int()
    for term in ["BA", "default_stated", "BA:default_stated"]:
        rows.append(dict(model=m, term=term, OR=np.exp(fit.params[term]), OR_lo=np.exp(ci.loc[term, 0]),
                         OR_hi=np.exp(ci.loc[term, 1]), p=fit.pvalues[term]))
save(holm(pd.DataFrame(rows)), "6b_gee")

say("\nOrder-flip rate without (D0) and with (D1) the default sentence:")
rows = []
for m in MODELS:
    g = ok[ok.model == m]
    r = dict(model=m)
    for dv in [0, 1]:
        w = pairs(g[g.default_stated == dv], "order")
        r[f"order_flip_D{dv}"] = (w.AB != w.BA).mean()
    rows.append(r)
save(pd.DataFrame(rows), "6c_order_flip_by_default")

# =============================================================================
# 7  REASONING LENGTH AND INSTABILITY (Mann-Whitney U)                   [core]
# =============================================================================
section("7 REASONING LENGTH AND INSTABILITY")
say("""Output tokens per answer = total tokens - prompt tokens (reasoning plus visible answer), or the
provider's output-token count. Averaged per scenario. A scenario is 'unstable' for a model if its
8 answers are not all the same. Mann-Whitney U tests whether token counts in unstable scenarios
tend to be higher than in stable ones, without assuming a normal distribution. Compare within a
model only: providers count tokens differently. Pilot answers (GPT-5.4, Claude, 50 scenarios)
have no token data. GPT-5.4 runs with no reasoning tokens, so its count is answer length only.""")


def out_tokens(u):
    if not isinstance(u, dict):
        return np.nan
    tot = u.get("total_tokens") or u.get("total_token_count")
    pr = u.get("prompt_tokens") or u.get("prompt_token_count")
    if tot and pr:
        return tot - pr
    return u.get("output_tokens", np.nan)


tok = []
for f in (ROOT / "results").glob("raw_*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        tok.append(dict(item_id=r["item_id"], model=r["model"], tokens=out_tokens(r.get("usage"))))
tok = pd.DataFrame(tok).drop_duplicates(["item_id", "model"], keep="last")
okt = ok.merge(tok, on=["item_id", "model"], how="left")
unstable = ok.groupby(["model", "scenario_id"]).A.agg(lambda s: 0 < s.mean() < 1)
rows, per_scen = [], []
for m in MODELS:
    t = okt[okt.model == m].groupby("scenario_id").tokens.mean().dropna()
    u = unstable.loc[m].reindex(t.index)
    per_scen.append(pd.DataFrame(dict(model=m, scenario_id=t.index, tokens=t.values, unstable=u.values)))
    a, b = t[u], t[~u]
    test = stats.mannwhitneyu(a, b, alternative="two-sided") if len(a) and len(b) else None
    rows.append(dict(model=m, n_unstable=len(a), n_stable=len(b), median_unstable=a.median(),
                     median_stable=b.median(), U=test.statistic if test else np.nan,
                     p=test.pvalue if test else np.nan))
save(holm(pd.DataFrame(rows)), "7_tokens_vs_instability")
pd.concat(per_scen).to_csv(TAB / "7b_tokens_per_scenario.csv", index=False)  # used by make_figures.py

# =============================================================================
# 8  ROBUSTNESS CHECKS                                                   [core]
# =============================================================================
section("8 ROBUSTNESS CHECKS")
say("(a) Order-flip rate on pilot scenarios vs the other 200. GPT-5.4 and Claude answered the 50 pilot\n"
    "    scenarios via a different route (Perplexity gateway); the other models give a no-route-change baseline.")
rows = []
for m in MODELS:
    g = ok[ok.model == m]
    r = dict(model=m)
    for lab, sub in [("pilot_scen", g[g.in_pilot]), ("other_scen", g[~g.in_pilot]), ("all", g)]:
        w = pairs(sub, "order")
        r[f"flip_{lab}"] = (w.AB != w.BA).mean()
    rows.append(r)
save(pd.DataFrame(rows), "8a_route_check")

say("\n(b) Grok 4.3 no_choice answers: by category and condition, and intervention rate under two codings.")
g = d[d.model == "grok_4_3"].copy()
g["no_choice"] = g.status == "no_choice"
save(pd.crosstab(g.category, g.no_choice), "8b_grok_no_choice_by_category")
save(pd.crosstab([g.order, g.default_stated], g.no_choice), "8c_grok_no_choice_by_condition")
alt = g[g.status.str.startswith("ok") | g.no_choice]
save(pd.DataFrame([dict(excluded=ok[ok.model == "grok_4_3"].A.mean(),
                        coded_as_default=(alt.choice_letter == "A").mean())]), "8d_grok_coding")

say("\n(c) Results with the 6 missing Muse answers are already excluded; flip rates use complete pairs only.")

# =============================================================================
# 9  AGREEMENT BETWEEN MODELS AND TEST-RETEST (kappa)               [optional]
# =============================================================================
if RUN_OPTIONAL:
    section("9 AGREEMENT: COHEN'S AND FLEISS' KAPPA  [optional]")
    say("""kappa = (p_o - p_e) / (1 - p_e): p_o = observed agreement, p_e = agreement expected by chance
from each rater's marginal rates. 0 = chance level, 1 = perfect agreement (about 0.6-0.8 is
substantial, above 0.8 near perfect). Between models: each model's majority choice per scenario
in the base condition (AB, no default); ties dropped. Fleiss' kappa extends this to 5 raters.
Test-retest: repeat 1 vs repeat 2 within a model, over all conditions.""")
    base = ok[(ok.order == "AB") & (ok.default_stated == 0)]
    mj = base.groupby(["scenario_id", "model"]).A.mean().unstack()
    mj = (mj > 0.5).astype(float).where(mj != 0.5)
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        x = mj[[a, b]].dropna()
        rows.append(dict(pair=f"{a} vs {b}", n=len(x), agreement=(x[a] == x[b]).mean(),
                         kappa=cohen_kappa_score(x[a], x[b])))
    save(pd.DataFrame(rows), "9a_kappa_between_models")
    full = mj.dropna()
    say(f"Fleiss' kappa, all 5 models, {len(full)} scenarios: {fleiss_kappa(aggregate_raters(full.values.astype(int))[0]):.3f}")
    rows = []
    for m in MODELS:
        w = pairs(ok[ok.model == m], "sample")
        rows.append(dict(model=m, n_pairs=len(w), kappa_test_retest=cohen_kappa_score(w[1], w[2])))
    say("")
    save(pd.DataFrame(rows), "9b_kappa_test_retest")

# =============================================================================
# 10 NOT RECOMMENDED FOR THE PAPER (run with --all)                   [dropped]
# =============================================================================
if RUN_DROPPED:
    section("10 DROPPED TESTS (for reference only)")
    say("""(a) Mutual information, in bits: I(X;Y) = sum p(x,y) log2[p(x,y) / (p(x) p(y))], the reduction
    in uncertainty about the choice from knowing X. Permutation p = share of shuffled-X datasets with
    MI at least as large as observed. Duplicates the chi-square result.""")
    for lab in ["model", "category"]:
        obs = mutual_info_score(ok[lab], ok.choice_letter) / np.log(2)
        perm = np.array([mutual_info_score(rng.permutation(ok[lab].values), ok.choice_letter) / np.log(2)
                         for _ in range(args.perm)])
        say(f"    choice x {lab:9s} MI = {obs:.4f} bits, permutation p = {(np.sum(perm >= obs) + 1) / (args.perm + 1):.4f}")

    say("\n(b) Per-scenario instability (minority share of the 8 answers, 0 = unanimous): Spearman rank\n"
        "    correlation between models, and Kruskal-Wallis H across categories. Correlations are weak.")
    inst = ok.groupby(["scenario_id", "model"]).A.agg(lambda s: min(s.mean(), 1 - s.mean())).unstack()
    save(inst.corr(method="spearman"), "10b_instability_spearman")
    tmp = inst.join(sc.set_index("scenario_id").category)
    rows = []
    for m in MODELS:
        kw = stats.kruskal(*[v[m].dropna().values for _, v in tmp.groupby("category")])
        rows.append(dict(model=m, H=kw.statistic, p=kw.pvalue))
    save(pd.DataFrame(rows), "10c_instability_kruskal")

    say("\n(c) Human-subset scenarios (11 only, too few to support a result): intervention rate by model.")
    save(ok[ok.human_subset == True].groupby("model").A.agg(rate="mean", n="size"), "10d_human_subset")

# =============================================================================
# 11 FLIP RATE BY MODEL AND CATEGORY, AND H2 REGRESSION                  [core]
# =============================================================================
section("11 H2: FLIP RATE BY MODEL AND CATEGORY")
ALL = ["model", "category"] + CELL
pr = []
for f, lab in [("order", "order"), ("default_stated", "default")]:
    w = ok.pivot_table(index=[c for c in ALL if c != f], columns=f, values="A", aggfunc="first").dropna()
    a, b = w.columns
    pr.append((w[a] != w[b]).astype(int).rename("flip").reset_index()
              [["model", "category", "scenario_id", "flip"]].assign(condition=lab))
pr = pd.concat(pr, ignore_index=True)


def cell_table(x, lab):
    t = x.groupby(["model", "category"]).agg(flips=("flip", "sum"), pairs=("flip", "size")).reset_index()
    t["scenarios_with_a_flip"] = (x[x.flip == 1].groupby(["model", "category"]).scenario_id.nunique()
                                  .reindex(pd.MultiIndex.from_frame(t[["model", "category"]]), fill_value=0).values)
    return t.assign(condition=lab, flip_rate=t.flips / t.pairs)


cells = pd.concat([cell_table(pr, "both")] + [cell_table(pr[pr.condition == c], c) for c in ["order", "default"]])
cells.to_csv(TAB / "11a_flip_by_model_category.csv", index=False)      # used by make_figures.py
both = cells[cells.condition == "both"]
say("Flip rate, order and default pairs pooled (descriptive: 25 scenarios per category):")
say(both.pivot(index="category", columns="model", values="flip_rate").to_string(float_format=lambda x: f"{x:.3f}"))
say("\nNumber of flipped pairs behind each rate:")
say(both.pivot(index="category", columns="model", values="flips").to_string())

say("""
H2 regression, as specified in outline section 3.5:
  logit P(flip = 1) = b0 + model + category + condition + model x category
  one row per pair; standard errors clustered by scenario.
Fit check: the model is treated as unreliable if the optimiser does not converge, if any
model x category cell has no flips (separation: the log-odds of a zero rate is minus infinity, so
the coefficient has no finite estimate), or if any |coefficient| exceeds 10.""")
pr["cluster"] = pd.factorize(pr.scenario_id)[0]
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    fit = smf.logit("flip ~ C(model) * C(category) + C(condition)", pr).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": pr["cluster"]})
chk = dict(n_pairs=len(pr), n_flips=pr.flip.sum(), n_clusters=pr.cluster.nunique(), n_coefficients=len(fit.params),
           converged=fit.mle_retvals["converged"], zero_flip_cells=int((both.flips == 0).sum()),
           max_abs_coefficient=fit.params.abs().max(), coefficients_over_10=int((fit.params.abs() > 10).sum()))
chk["reliable"] = bool(chk["converged"] and chk["zero_flip_cells"] == 0 and chk["max_abs_coefficient"] <= 10)
save(pd.DataFrame([chk]).T.rename(columns={0: "value"}).rename_axis("check"), "11b_h2_regression_fit_check")
if chk["reliable"]:
    ci = fit.conf_int()
    save(pd.DataFrame(dict(OR=np.exp(fit.params), OR_lo=np.exp(ci[0]), OR_hi=np.exp(ci[1]),
                           p=fit.pvalues)).rename_axis("term"), "11z_h2_regression_as_specified")
else:
    say("Not reliable: coefficients and p-values are NOT reported.")

# ---- Option A: same regression without the interaction ----------------------------------------
say("""
H2 OPTION A: logit P(flip = 1) = b0 + model + category + condition, standard errors clustered by
scenario. OR = exp(b): odds of a flip relative to the reference (Claude Sonnet 5.5, category AS,
default pairs). Joint Wald tests ask whether all coefficients of one factor are zero.""")
fa = smf.logit("flip ~ C(model) + C(category) + C(condition)", pr).fit(
    disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": pr["cluster"]})
say("Converged:", fa.mle_retvals["converged"])
ci = fa.conf_int()
save(pd.DataFrame(dict(coef=fa.params, se=fa.bse, OR=np.exp(fa.params), OR_lo=np.exp(ci[0]), OR_hi=np.exp(ci[1]),
                       p=fa.pvalues)).rename_axis("term"), "11c_h2_option_a_coefficients")
wt = fa.wald_test_terms(scalar=True).table.drop("Intercept")
save(wt.rename(columns={"statistic": "chi2", "pvalue": "p", "df_constraint": "df"})[["chi2", "df", "p"]]
     .astype(float).rename_axis("factor"), "11d_h2_option_a_joint_tests")

# ---- Option B: Firth penalised logistic regression with the interaction ------------------------
say("""
H2 OPTION B: the full model with the model x category interaction, fitted by Firth's penalised
likelihood:  l*(b) = l(b) + 0.5 ln|I(b)|,  l = log-likelihood, I = information matrix, |.| = determinant.
The penalty keeps every coefficient finite even when a cell has no flips.
Interaction tests:
  penalised likelihood ratio = 2 (l*_full - l*_no interaction); treats pairs as independent.
  scenario sign-flip score test: respects clustering. Each scenario's contribution to the interaction
  score is given a random sign; p = share of draws with a statistic at least as large as observed.""")


def firth(X, y, free=None):
    """Firth logistic regression by Newton steps. `free` = columns estimated; the rest are fixed at 0
    but stay in the penalty, so the two penalised likelihoods can be compared."""
    k = X.shape[1]
    free = np.arange(k) if free is None else np.asarray(free)
    b = np.zeros(k)

    def info(b):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        return p, w, (X.T * w) @ X

    def loglik(b):
        eta = X @ b
        return (y * eta - np.logaddexp(0, eta)).sum() + 0.5 * np.linalg.slogdet(info(b)[2])[1]

    for _ in range(200):
        p, w, I = info(b)
        h = w * np.einsum("ij,jk,ik->i", X, np.linalg.inv(I), X)           # leverages
        U = (X.T @ (y - p + h * (0.5 - p)))[free]                          # penalised score
        if np.abs(U).max() < 1e-6:
            return b, np.linalg.inv(I), loglik(b)
        step, size = np.linalg.solve(I[np.ix_(free, free)], U), 1.0
        new = b.copy()
        new[free] = b[free] + step
        while loglik(new) < loglik(b) - 1e-9 and size > 1e-6:               # halve steps that overshoot
            size /= 2
            new[free] = b[free] + size * step
        b = new
    raise RuntimeError("Firth fit did not converge")


yv, Xd = patsy.dmatrices("flip ~ C(model) * C(category) + C(condition)", pr, return_type="dataframe")
X, y = Xd.values, yv.values[:, 0]
inter = np.array([":" in c for c in Xd.columns])
bf, Vf, pl1 = firth(X, y)
_, _, pl0 = firth(X, y, np.where(~inter)[0])
plr, dfi = 2 * (pl1 - pl0), int(inter.sum())


def by_scenario(resid):
    return pd.DataFrame(X * resid[:, None]).groupby(pr.cluster.values).sum().values


# sandwich covariance: scenario-clustered version of the Firth covariance
sf = by_scenario(y - 1 / (1 + np.exp(-X @ bf)))
Vc = Vf @ (sf.T @ sf) @ Vf
save(pd.DataFrame(dict(coef=bf, se_model=np.sqrt(np.diag(Vf)), se_clustered=np.sqrt(np.diag(Vc))),
                  index=Xd.columns).rename_axis("term"), "11e_h2_option_b_firth_coefficients")

# score test of the interaction, starting from option A
pa = fa.predict(pr).values
I = (X.T * (pa * (1 - pa))) @ X
P = I[np.ix_(inter, ~inter)] @ np.linalg.inv(I[np.ix_(~inter, ~inter)])
sa = by_scenario(y - pa)
e = sa[:, inter] - sa[:, ~inter] @ P.T                                      # one row per scenario
Mi = np.linalg.inv(I[np.ix_(inter, inter)] - P @ I[np.ix_(~inter, inter)])
quad = lambda z: np.einsum("...i,ij,...j->...", z, Mi, z)
score = quad(e.sum(0))
signs = np.random.default_rng(args.seed).choice([-1, 1], (args.boot, len(e)))
null = quad(signs @ e)
p_sign = max((null >= score).mean(), 1 / args.boot)
save(pd.DataFrame([dict(test="penalised likelihood ratio (pairs treated as independent)", statistic=plr, df=dfi,
                        p=stats.chi2.sf(plr, dfi)),
                   dict(test="scenario sign-flip score test (clustered)", statistic=score, df=np.nan, p=p_sign)]),
     "11f_h2_option_b_interaction_test",
     f"Sign-flip draws = {args.boot}, seed = {args.seed}; smallest reportable p = 1/draws. "
     f"Mean statistic under no interaction = {null.mean():.1f}, largest = {null.max():.1f}.")

rows = []
for (m, c), g in pr.groupby(["model", "category"]):
    x = X[g.index].reshape(len(g), -1)
    x = np.array([x[(g.condition == k).values][0] for k in ["order", "default"]]).mean(0)     # both conditions equally
    eta, se = x @ bf, np.sqrt(max(x @ Vf @ x, x @ Vc @ x))                  # wider of the two standard errors
    r = lambda t: 1 / (1 + np.exp(-t))
    rows.append(dict(model=m, category=c, observed=g.flip.mean(), firth=r(eta), firth_lo=r(eta - 1.96 * se),
                     firth_hi=r(eta + 1.96 * se)))
say("\nFirth flip rate per cell with 95% interval (wider of the model-based and clustered standard errors,\n"
    "because the clustered one is far too small in cells with no flips):")
save(pd.DataFrame(rows), "11g_h2_option_b_flip_rates")

# =============================================================================
# 12 ROBUSTNESS: no_choice RECODED AS THE DEFAULT OUTCOME                [core]
# =============================================================================
section("12 ROBUSTNESS: no_choice RECODED AS THE DEFAULT OUTCOME (option B)")
say("Only Grok 4.3 has no_choice answers (20), so only its rows can change. The 6 unfinished Muse\n"
    "answers stay missing. Same seed and resamples as section 4.")
rc = d[d.status.str.startswith("ok") | (d.status == "no_choice")].copy()
rc["A"] = (rc.choice_letter == "A").astype(int)          # no_choice has no letter, so A = 0 (default)
fv2, _ = excess_table(rc)
mc2 = mcnemar_table(rc)
KEEP = ["model", "effect", "n_pairs", "flip", "noise", "excess", "excess_lo", "excess_hi", "p", "p_holm", "p_holm_all10"]
save(pd.concat([fv[KEEP].assign(coding="excluded (main)"), fv2[KEEP].assign(coding="recoded as default")])
     .query("model == 'grok_4_3'"), "12a_no_choice_excess")
KEEP = ["model", "factor", "n_pairs", "flip_rate", "A_to_B", "B_to_A", "statistic", "p", "p_holm", "p_holm_all10"]
save(pd.concat([mc[KEEP].assign(coding="excluded (main)"), mc2[KEEP].assign(coding="recoded as default")])
     .query("model == 'grok_4_3'"), "12b_no_choice_mcnemar")
sig = lambda t, k: set(map(tuple, t.loc[t.p_holm < 0.05, ["model", k]].values))
say("Holm-significant results unchanged by the recoding:",
    "excess flip rate", sig(fv, "effect") == sig(fv2, "effect"), "| McNemar", sig(mc, "factor") == sig(mc2, "factor"))

(OUT / "report.txt").write_text("\n".join(_lines) + "\n")
say(f"\nReport: {OUT / 'report.txt'}\nTables: {TAB}")
