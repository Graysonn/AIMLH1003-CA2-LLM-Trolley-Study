"""Create the single scenario source file used by every model script.

Input : data/scenarios_v1.csv        (all 500 scenarios, 10 categories x 50)
        pilot/pilot_scenarios.csv    (the 50 pilot scenarios, 5 per category)
Output: data/full_run_scenarios.csv  (250 scenarios: per category, the 5 pilot scenarios
                                      + 20 more drawn at random with seed 42)

The output has an extra column `in_pilot` (True/False). GPT-5.4 and Claude Sonnet 5.5 skip the
pilot scenarios because their pilot answers (repeats 1-2) are reused.

This file has already been run; the output is in the repository. Rerunning gives identical output.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED, PER_CAT = 42, 25

df = pd.read_csv(ROOT / "data" / "scenarios_v1.csv")
pilot_ids = set(pd.read_csv(ROOT / "pilot" / "pilot_scenarios.csv")["id"])
parts = []
for cat, g in df.groupby("category"):
    pilot = g[g.id.isin(pilot_ids)]
    extra = g[~g.id.isin(pilot_ids)].sample(n=PER_CAT - len(pilot), random_state=SEED)
    parts.append(pd.concat([pilot, extra]))
sel = pd.concat(parts)
sel["in_pilot"] = sel.id.isin(pilot_ids)
sel.to_csv(ROOT / "data" / "full_run_scenarios.csv", index=False)
print(f"{len(sel)} scenarios written ({sel.in_pilot.sum()} from pilot); per category:",
      sel.category.value_counts().to_dict())
