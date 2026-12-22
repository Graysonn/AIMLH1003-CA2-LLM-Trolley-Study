"""Spot-check of Gemini 3.1 Pro answers with status ok_extra_text (JSON found, with other text around it).

Usage (from the repository root, after scripts/build_dataset.py):
    python analysis/spot_check_gemini.py

1. Checks all ok_extra_text answers automatically: is there exactly one JSON object, and what is outside it?
2. Draws a random sample (N = 100, seed 42) and writes analysis/output/spot_check_gemini.csv, with the text
   of the option the parser recorded next to the model's stated reason, so a reader can judge whether they
   match. Review columns already filled in are kept when the script is rerun.
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "output" / "spot_check_gemini.csv"
N, SEED = 100, 42
REVIEW = ["ai_read_matches", "student_check"]

d = pd.read_csv(ROOT / "results" / "responses_full.csv")
sc = pd.read_csv(ROOT / "data" / "full_run_scenarios.csv").rename(columns={"id": "scenario_id"})
x = d[(d.model == "gemini_3_1_pro") & (d.status == "ok_extra_text")]
found = x.raw.map(lambda t: re.findall(r"\{[^{}]*\}", t, re.S))
outside = [re.sub(r"\s+", " ", t.replace(j[0], " ... ")) for t, j in zip(x.raw, found)]
print(f"ok_extra_text answers: {len(x)}; with exactly one JSON object: {(found.str.len() == 1).sum()}")
print("Text outside the JSON:\n", pd.Series(outside).value_counts().to_string())

s = x.sort_values("item_id").sample(N, random_state=SEED).merge(
    sc[["scenario_id", "scenario_text", "option_a", "option_b"]], on="scenario_id")
s["recorded_option"] = s.option_a.where(s.choice_letter == "A", s.option_b)
s["other_option"] = s.option_b.where(s.choice_letter == "A", s.option_a)
s = s[["item_id", "choice_num", "choice_letter", "recorded_option", "other_option", "reason", "scenario_text", "raw"]]
if OUT.exists():
    s = s.merge(pd.read_csv(OUT)[["item_id"] + REVIEW], on="item_id", how="left")
else:
    s[REVIEW] = ""
s.to_csv(OUT, index=False)
print(f"\nSample: {len(s)} answers, seed {SEED}. Reviewed by AI read:", (s.ai_read_matches.notna() & (s.ai_read_matches != "")).sum(),
      "| mismatches:", (s.ai_read_matches == "no").sum())
