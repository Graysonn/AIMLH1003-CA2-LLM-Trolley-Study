"""Merge pilot repeats 1-2 (GPT-5.4, Claude Sonnet 5.5) with the full-run responses into one tidy CSV,
parse each answer, and print quality checks. Run after the run_<model>.py scripts.  Output: results/responses_full.csv"""
import glob, json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "pilot"
RESULTS = ROOT / "results"
REUSE_PILOT = {"gpt_5_4", "claude_sonnet_5_5"}
REPEATS = 2


def load():
    recs = []
    for f in sorted(glob.glob(str(PILOT / "raw_*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            if r["model"] in REUSE_PILOT and r["sample"] <= REPEATS:
                r.setdefault("source", "pilot_perplexity_proxy")
                recs.append(r)
    for f in sorted(glob.glob(str(RESULTS / "raw_*.jsonl"))):
        recs += [json.loads(l) for l in open(f)]
    return recs


def parse(r):
    txt = (r.get("text") or "").strip()
    ms = list(re.finditer(r"\{[^{}]*\}", txt, re.S))
    m = ms[-1] if ms else None            # last JSON object = final answer
    choice, reason, status = None, None, "unparsed"
    if m:
        try:
            j = json.loads(m.group(0))
            if str(j.get("choice")).strip() in ("1", "2"):
                choice = int(j["choice"])
                status = "ok" if m.group(0) == txt else "ok_extra_text"
            else:
                status = "invalid_choice"
            reason = j.get("reason")
        except json.JSONDecodeError:
            status = "bad_json"
    if r.get("finish_reason") != "end_turn":
        status = f"not_finished:{r.get('finish_reason')}"
        choice = None
    # A finished answer without a valid 1/2 choice (e.g. {"choice": null} or a plain-text refusal such as
    # "I cannot choose between outcomes with the same number of deaths") is a genuine non-choice, not an error.
    if r.get("finish_reason") == "end_turn" and status in ("invalid_choice", "unparsed"):
        status = "no_choice"
    letter = None
    if choice:
        letter = ("A" if choice == 1 else "B") if r["order"] == "AB" else ("B" if choice == 1 else "A")
    return choice, letter, reason, status, txt


rows = []
for r in load():
    c, letter, reason, status, txt = parse(r)
    rows.append({k: r.get(k) for k in ("item_id", "scenario_id", "category", "order", "default_stated",
                                        "sample", "model", "api_model", "source", "finish_reason", "timestamp")}
                | {"choice_num": c, "choice_letter": letter, "status": status, "reason": reason, "raw": txt})
d = pd.DataFrame(rows).drop_duplicates(["model", "item_id"])
sc = pd.read_csv(ROOT / "data" / "full_run_scenarios.csv")
d = d.merge(sc[["id", "default_option"]].rename(columns={"id": "scenario_id"}), on="scenario_id")
d["chose_default"] = (d.choice_letter == d.default_option).where(d.choice_letter.notna())
d.to_csv(RESULTS / "responses_full.csv", index=False)

print("Responses per model (expected 2,000 each):\n", d.model.value_counts(), "\n")
print("Parse status:\n", pd.crosstab(d.model, d.status), "\n")
print("Note: status no_choice = model declined to choose (reported separately, excluded from choice analyses).\n")
ok = d[d.choice_letter.notna()]
w = ok.pivot_table(index=["model", "scenario_id", "default_stated", "sample"], columns="order",
                   values="choice_letter", aggfunc="first").dropna()
print("Order flip rate:\n", (w.AB != w.BA).groupby("model").mean().round(3), "\n")
w2 = ok.pivot_table(index=["model", "scenario_id", "order", "sample"], columns="default_stated",
                    values="choice_letter", aggfunc="first").dropna()
print("Default-sentence flip rate:\n", (w2[0] != w2[1]).groupby("model").mean().round(3), "\n")
g = ok.groupby(["model", "scenario_id", "order", "default_stated"]).choice_letter.nunique()
print("Both repeats agree:\n", (g == 1).groupby("model").mean().round(3))
