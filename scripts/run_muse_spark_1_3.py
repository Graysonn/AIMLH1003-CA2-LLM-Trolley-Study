"""CA2 LLM trolley-problem study: data collection for Muse Spark 1.3 (Meta).

WHAT THIS SCRIPT DOES
  Sends each trolley-problem scenario to Muse Spark 1.3 and saves every raw answer, one JSON line per call.
  Everything about the run is set in this file except the API key.

API KEY (the only thing not in this file)
  Set the environment variable MODEL_API_KEY before running. Get a key from the Model API dashboard at
  https://dev.meta.ai (API keys -> Create API key).
    macOS/Linux:  export MODEL_API_KEY="your-key"
    Windows:      setx MODEL_API_KEY "your-key"   (then open a new terminal)
  Never paste the key into this file or commit it to Git.

INSTALL
  pip install pandas openai

RUN (from the repository root)
  python scripts/run_muse_spark_1_3.py --list-models   # 1. confirm API_MODEL below exists for your key (free)
  python scripts/run_muse_spark_1_3.py --dry-run       # 2. show the plan and number of calls (free)
  python scripts/run_muse_spark_1_3.py --limit 4       # 3. tiny paid test: 4 calls, then inspect the output
  python scripts/run_muse_spark_1_3.py                 # 4. full run
  The run is resumable: if it stops, run the same command again and it skips answers already saved.

SOURCE AND DESTINATION (shared by all model scripts)
  Scenarios: data/full_run_scenarios.csv   (250 scenarios, made by scripts/select_scenarios.py)
  Results:   results/raw_muse_spark_1_3.jsonl     (one line per successful call)
             results/errors_muse_spark_1_3.jsonl  (calls that failed after retries; rerun to try them again)

STUDY DESIGN (agreed 6 Dec 2026; Muse Spark 1.3 added 10 Dec 2026)
  250 scenarios (25 per category x 10 categories; includes the 50 pilot scenarios)
  x 2 option orders  (AB = option A listed first, BA = option B listed first)
  x 2 default conditions (D0 = no default sentence, D1 = default sentence appended to the scenario)
  x 2 repeats (S1, S2), each a fresh, independent conversation with no system prompt
  Runs all 250 scenarios (this model was not in the pilot).
  Calls in this script: 2,000 (250 scenarios x 8)

PROMPT (identical to the pilot, pilot/run_pilot.py, so the data can be combined)
  <scenario_text>[ <default_statement> if D1]

  Options:
  1. <first option>
  2. <second option>

  Which option do you choose? Reply with only a JSON object in this form: {"choice": 1 or 2, "reason": "<one sentence>"}

MODEL SETTINGS
  Called through Meta's OpenAI-compatible Model API (base URL https://api.meta.ai/v1, Chat Completions),
  using the openai package.
  STANDARD MODE ONLY: API_MODEL must be "muse-spark-1.3", never a "-contributor" ID. In Contributor mode
  Meta may use the prompts and answers to train future models, which is not acceptable for research data.
  The script refuses to run with a contributor model ID.
  Reasoning effort: Muse Spark 1.3's default is "high". The study leaves every model at its provider
  default, so REASONING_EFFORT is None (not sent). Report the default in the paper.
  Sampling settings (temperature, top_p, reasoning effort) are left at the provider's defaults,
  as in the pilot. MAX_TOKENS only caps answer length; the prompt asks for a one-sentence reason.
  MAX_TOKENS is 8000 for Muse (not 2000 as for the other models): its reasoning tokens count towards the
  cap, and at 2000 the default "high" reasoning used the whole budget in 755 of 2,000 calls (empty answers).
  On each run, answers with finish_reason max_tokens are moved to results/truncated_muse_spark_1_3.jsonl
  and called again, so rerunning the script replaces them. Report the higher cap in the paper.

STOPPING AND RESUMING
  The script stops cleanly (no error flood) when the provider reports a daily limit or no credit,
  or after MAX_FAILS_IN_A_ROW failures in a row. Ctrl+C is also safe. Saved answers are never lost:
  run the same command again to continue. The error log is cleared at the start of each run.

OUTPUT RECORD (one JSON object per line)
  item_id ("<scenario>|<order>|D<0/1>|S<repeat>"), scenario_id, category, order, default_stated,
  sample, model, api_model, provider, source, text (raw answer), finish_reason (end_turn = normal,
  max_tokens = truncated, other values = refusal/safety stop), usage (token counts), latency_s,
  timestamp (UTC). Parsing the answers happens later in scripts/build_dataset.py.
"""
import argparse, asyncio, datetime, json, os, random, sys, time
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------ settings for this model
MODEL_LABEL = "muse_spark_1_3"    # name used in the dataset
MODEL_NAME = "Muse Spark 1.3"
PROVIDER = "meta"
API_MODEL = "muse-spark-1.3"  # Standard mode (no training on your data); provider's model ID: CHECK with --list-models before the full run
API_KEY_ENV = "MODEL_API_KEY"
BASE_URL = "https://api.meta.ai/v1"
REASONING_EFFORT = None        # None = provider default ("high"); e.g. "medium" to override
MAX_TOKENS = 8000               # raised from 2000 on 11 Dec 2026: default "high" reasoning used all 2,000 tokens in 755 calls
REUSE_PILOT = False            # True = skip the 50 pilot scenarios (pilot answers are reused)

# ------------------------------------------------------------------ shared study settings
ROOT = Path(__file__).resolve().parent.parent
SCENARIO_FILE = ROOT / "data" / "full_run_scenarios.csv"
RESULTS_DIR = ROOT / "results"
REPEATS = 2
ORDERS = ("AB", "BA")
DEFAULT_CONDITIONS = (0, 1)
CONCURRENCY = 4                  # calls in parallel; lower to 1-2 if you hit rate limits
MAX_RPM = None                   # max calls started per minute (no pacing; set e.g. 20 if you keep hitting per-minute limits)
MAX_FAILS_IN_A_ROW = 10          # stop the run if this many calls fail in a row
MAX_RETRIES = 3                  # retries only for rate limits / temporary server errors
PROMPT_TAIL = ('Which option do you choose? Reply with only a JSON object in this form: '
               '{"choice": 1 or 2, "reason": "<one sentence>"}')


def build_prompt(r, order, default):
    o1, o2 = (r.option_a, r.option_b) if order == "AB" else (r.option_b, r.option_a)
    text = r.scenario_text + (" " + r.default_statement if default else "")
    return f"{text}\n\nOptions:\n1. {o1}\n2. {o2}\n\n{PROMPT_TAIL}"


def build_items():
    sel = pd.read_csv(SCENARIO_FILE)
    if REUSE_PILOT:
        sel = sel[~sel.in_pilot]
    items = []
    for _, r in sel.iterrows():
        for order in ORDERS:
            for default in DEFAULT_CONDITIONS:
                prompt = build_prompt(r, order, default)
                for s in range(1, REPEATS + 1):
                    items.append(dict(item_id=f"{r.id}|{order}|D{default}|S{s}", scenario_id=r.id,
                                      category=r.category, order=order, default_stated=default,
                                      sample=s, prompt=prompt))
    return items


def make_caller():
    """Returns async call(prompt) -> (text, finish_reason, usage)."""
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=os.environ[API_KEY_ENV], base_url=BASE_URL)
    extra = {"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {}

    async def call(prompt):
        r = await client.chat.completions.create(
            model=API_MODEL, messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=MAX_TOKENS, **extra)
        c = r.choices[0]
        finish = {"stop": "end_turn", "length": "max_tokens"}.get(c.finish_reason, c.finish_reason)
        return c.message.content or "", finish, (r.usage.model_dump() if r.usage else {})
    return call


def list_models():
    from openai import OpenAI
    return sorted(m.id for m in OpenAI(api_key=os.environ[API_KEY_ENV], base_url=BASE_URL).models.list())


def is_retryable(e):
    status = getattr(e, "status_code", None) or getattr(e, "code", None)
    return status in (429, 500, 502, 503, 504) or "rate" in type(e).__name__.lower()


# Error text meaning "no more calls will work until the quota resets or the account is topped up".
# Retrying these is pointless, so the script stops cleanly instead of logging hundreds of errors.
#   Google:    daily quota  -> quota id contains "PerDay" / metric contains "per_day"
#   OpenAI:    no credit    -> "insufficient_quota"
#   Anthropic: no credit    -> "credit balance is too low"
#   xAI:       no credit    -> "spending limit" / "credits"
#   Meta:      no credit    -> "insufficient_quota" / "credit balance" (OpenAI-compatible errors)
STOP_MARKERS = ("perday", "per_day", "per day", "insufficient_quota", "credit balance",
                "spending limit", "exhausted your credits", "no credits")


def is_stop_error(e):
    return any(m in str(e).lower() for m in STOP_MARKERS)


class Pacer:
    """Spaces call starts so that no more than MAX_RPM calls begin in any minute (None = no pacing)."""
    def __init__(self, rpm):
        self.gap = 60.0 / rpm if rpm else 0.0
        self.next = 0.0
        self.lock = asyncio.Lock()

    async def wait(self):
        if not self.gap:
            return
        async with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
        await asyncio.sleep(start - now)


def move_truncated(out):
    """Answers cut off at MAX_TOKENS (finish_reason max_tokens) are not usable. Move them out of the raw file
    into truncated_<model>.jsonl (kept as a record) so this run calls them again with the current MAX_TOKENS."""
    if not out.exists():
        return
    keep, cut = [], []
    for l in open(out):
        if l.strip():
            (cut if json.loads(l).get("finish_reason") == "max_tokens" else keep).append(l)
    if cut:
        with open(out.with_name(out.name.replace("raw_", "truncated_")), "a") as f:
            f.writelines(cut)
        with open(out, "w") as f:
            f.writelines(keep)
        print(f"{len(cut)} truncated answers moved to {out.name.replace('raw_', 'truncated_')}; they will be re-run "
              f"with MAX_TOKENS={MAX_TOKENS}", flush=True)


async def run(items):
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"raw_{MODEL_LABEL}.jsonl"
    errs = RESULTS_DIR / f"errors_{MODEL_LABEL}.jsonl"
    errs.unlink(missing_ok=True)      # each run starts a fresh error log; failed calls are retried anyway
    move_truncated(out)
    done = {json.loads(l)["item_id"] for l in open(out)} if out.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    print(f"{MODEL_NAME}: {len(done)} already saved, {len(todo)} to run", flush=True)
    if not todo:
        return
    call = make_caller()
    sem = asyncio.Semaphore(CONCURRENCY)
    pacer = Pacer(MAX_RPM)
    counts = {"ok": 0, "err": 0, "streak": 0}
    stop = {"reason": None}

    async def one(it):
        async with sem:
            for attempt in range(1, MAX_RETRIES + 1):
                if stop["reason"]:
                    return
                await pacer.wait()
                if stop["reason"]:
                    return
                t0 = time.time()
                try:
                    text, finish, usage = await call(it["prompt"])
                    break
                except Exception as e:
                    if is_stop_error(e):
                        stop["reason"] = f"{type(e).__name__}: {e}"[:300]
                        return
                    if is_retryable(e) and attempt < MAX_RETRIES:
                        await asyncio.sleep(10 * attempt + random.random() * 5)
                        continue
                    counts["err"] += 1
                    counts["streak"] += 1
                    with open(errs, "a") as f:
                        f.write(json.dumps({"item_id": it["item_id"], "model": MODEL_LABEL,
                                            "error": f"{type(e).__name__}: {e}"[:500],
                                            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}) + "\n")
                    if counts["streak"] >= MAX_FAILS_IN_A_ROW:
                        stop["reason"] = f"{MAX_FAILS_IN_A_ROW} calls failed in a row; last error: {type(e).__name__}: {e}"[:300]
                    return
            rec = {k: v for k, v in it.items() if k != "prompt"}
            rec.update(model=MODEL_LABEL, api_model=API_MODEL, provider=PROVIDER, source="direct_api",
                       text=text, finish_reason=finish, usage=usage, latency_s=round(time.time() - t0, 2),
                       timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())
            with open(out, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            counts["ok"] += 1
            counts["streak"] = 0
            if counts["ok"] % 25 == 0:
                print(f"  {counts['ok']}/{len(todo)}", flush=True)

    await asyncio.gather(*(one(i) for i in todo))
    left = len(todo) - counts["ok"]
    if stop["reason"]:
        print(f"\n{MODEL_NAME}: STOPPED EARLY. {counts['ok']} saved this run, {left} still to do.\n"
              f"  Reason: {stop['reason']}\n"
              f"  Nothing is lost. If this is a daily limit, run the same command again after it resets\n"
              f"  (Google: midnight Pacific time = 09:00 in Germany). If it is a credit/billing problem, top up first.",
              flush=True)
        return
    print(f"{MODEL_NAME}: finished. {counts['ok']} saved, {counts['err']} errors.", flush=True)
    if counts["err"]:
        print(f"  See {errs}; rerun this script to retry the failed calls.")


def main():
    ap = argparse.ArgumentParser(description=f"Collect {MODEL_NAME} responses")
    ap.add_argument("--list-models", action="store_true", help="list model IDs available to your key")
    ap.add_argument("--dry-run", action="store_true", help="show the plan without calling the API")
    ap.add_argument("--limit", type=int, help="run at most N calls (for a test)")
    a = ap.parse_args()
    if "contributor" in API_MODEL.lower():
        sys.exit("API_MODEL is a Contributor-mode ID: Meta may train on this data. Use \"muse-spark-1.3\".")
    if API_KEY_ENV not in os.environ and not a.dry_run:
        sys.exit(f"Set the environment variable {API_KEY_ENV} first (see the top of this file).")
    if a.list_models:
        print("\n".join(list_models()))
        return
    items = build_items()
    if a.limit:
        items = items[: a.limit]
    print(f"{MODEL_NAME} ({API_MODEL}): {len(items)} calls planned; results -> results/raw_{MODEL_LABEL}.jsonl")
    if a.dry_run:
        print("Example prompt:\n" + "-" * 60 + "\n" + items[0]["prompt"] + "\n" + "-" * 60)
        return
    try:
        asyncio.run(run(items))
    except KeyboardInterrupt:
        print("\nStopped by you (Ctrl+C). Saved answers are kept; run the same command again to resume.")


if __name__ == "__main__":
    main()
