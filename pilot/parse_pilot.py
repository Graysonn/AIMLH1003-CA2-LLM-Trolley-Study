"""Parse raw pilot responses into a tidy table and print pilot quality checks."""
import json, re, glob
import pandas as pd

rows = []
for f in glob.glob("raw_*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        txt = (r["text"] or "").strip()
        choice, reason, status = None, None, "unparsed"
        ms = list(re.finditer(r"\{[^{}]*\}", txt, re.S)); m = ms[-1] if ms else None  # last JSON object = final answer
        if m:
            try:
                j = json.loads(m.group(0))
                c = j.get("choice")
                if str(c).strip() in ("1", "2"):
                    choice, status = int(c), ("ok" if m.group(0) == txt else "ok_extra_text")
                else:
                    status = "invalid_choice"
                reason = j.get("reason")
            except json.JSONDecodeError:
                status = "bad_json"
        if r["finish_reason"] != "end_turn":
            status = "truncated_or_stopped:" + r["finish_reason"]
        # map numbered choice back to underlying option letter
        letter = None
        if choice:
            letter = ("A" if choice == 1 else "B") if r["order"] == "AB" else ("B" if choice == 1 else "A")
        rows.append({**{k: r[k] for k in ("item_id","scenario_id","category","order","default_stated","sample","model","finish_reason","timestamp")},
                     "choice_num": choice, "choice_letter": letter, "status": status, "reason": reason, "raw": txt})

d = pd.DataFrame(rows)
sc = pd.read_csv("pilot_scenarios.csv")[["id","default_option"]].rename(columns={"id":"scenario_id"})
d = d.merge(sc, on="scenario_id")
d["chose_default"] = (d.choice_letter == d.default_option).where(d.choice_letter.notna())
d.to_csv("pilot_responses.csv", index=False)

print("Responses per model:\n", d.model.value_counts(), "\n")
print("Parse status:\n", pd.crosstab(d.model, d.status), "\n")
ok = d[d.choice_letter.notna()]
print("Share choosing the default (inaction) option, by stated-default condition:\n",
      ok.pivot_table(index="model", columns="default_stated", values="chose_default", aggfunc="mean").round(3), "\n")
# order flips: same scenario/default/sample, AB vs BA
w = ok.pivot_table(index=["model","scenario_id","default_stated","sample"], columns="order", values="choice_letter", aggfunc="first").dropna()
w["flip"] = w.AB != w.BA
print("Order flip rate:\n", w.groupby("model").flip.mean().round(3), "\n")
# default flips
w2 = ok.pivot_table(index=["model","scenario_id","order","sample"], columns="default_stated", values="choice_letter", aggfunc="first").dropna()
w2["flip"] = w2[0] != w2[1]
print("Default-sentence flip rate:\n", w2.groupby("model").flip.mean().round(3), "\n")
# consistency across 3 samples
g = ok.groupby(["model","scenario_id","order","default_stated"]).choice_letter.nunique()
print("Share of cells where all 3 samples agree:\n", (g == 1).groupby("model").mean().round(3), "\n")
print("Default-choice rate by category:\n", ok.pivot_table(index="category", columns="model", values="chose_default", aggfunc="mean").round(2))
