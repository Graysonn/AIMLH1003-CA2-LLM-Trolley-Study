"""CA2 LLM trolley-problem study: Gemini 3.1 Pro (Google) via the Gemini BATCH API.

WHAT THIS SCRIPT DOES
  The same calls as scripts/run_gemini_3_1_pro.py, sent as one batch job instead of one call at a time.
  Google charges batch requests at 50% of the standard price and aims to finish within 24 hours
  (https://ai.google.dev/gemini-api/docs/batch-api). Answers go into the SAME results file as the
  standard script, so the two can be mixed: anything already saved is skipped.
  Everything about the run is set in this file except the API key.

API KEY (the only thing not in this file)
  Uses GEMINI_API_KEY, the same billing-enabled key as run_gemini_3_1_pro.py (batch is paid tier only).
    Windows (PowerShell):  $env:GEMINI_API_KEY = "your-key"
    macOS/Linux:           export GEMINI_API_KEY="your-key"
  Never paste the key into this file or commit it to Git.

INSTALL
  pip install pandas google-genai

RUN (from the repository root)
  python scripts/run_gemini_3_1_pro_batch.py --dry-run    # 1. show how many calls would be sent (free)
  python scripts/run_gemini_3_1_pro_batch.py --limit 4    # 2. optional tiny test batch of 4 calls
  python scripts/run_gemini_3_1_pro_batch.py              # 3. submit the batch (all calls not yet saved)
  python scripts/run_gemini_3_1_pro_batch.py              # 4. run again later: shows progress, and once the
                                                           #    job has finished, saves the answers
  python scripts/run_gemini_3_1_pro_batch.py --wait       # or: keep checking every 2 minutes until done
  python scripts/run_gemini_3_1_pro_batch.py --cancel     # cancel the current job
  Running the script while a job is in progress never submits a second job.
  Do not run run_gemini_3_1_pro.py at the same time as a batch job, or the same calls are paid for twice.

SOURCE AND DESTINATION (shared by all model scripts)
  Scenarios: data/full_run_scenarios.csv
  Results:   results/raw_gemini_3_1_pro.jsonl        (same file as the standard script; source = "batch_api")
             results/errors_gemini_3_1_pro.jsonl     (requests the batch could not answer; run again to resend)
  Job files: results/batch_gemini_3_1_pro_job.json      (the job currently in progress)
             results/batch_gemini_3_1_pro_requests.jsonl (exactly what the most recent job sent)

STUDY DESIGN AND PROMPT
  Identical to run_gemini_3_1_pro.py (250 scenarios x 2 orders x 2 default conditions x 2 repeats = 2,000
  calls), built by the same code. Each request is independent, with no system prompt. Sampling settings
  are the provider defaults; only MAX_TOKENS is set, to the same value as the standard script.

METHOD NOTE FOR THE PAPER
  Batch and standard calls use the same model ID, prompt and settings, but Google may serve them on
  different infrastructure. Each record's source field ("direct_api" or "batch_api") lets the analysis
  check whether the route makes any difference.

OUTPUT RECORD
  Same fields as run_gemini_3_1_pro.py, with source = "batch_api", latency_s = null (not measured for
  batch requests) and batch_job = the job name.
"""
import argparse, datetime, json, os, sys, time
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------ settings for this model
MODEL_LABEL = "gemini_3_1_pro"          # same label as the standard script: answers go in the same file
MODEL_NAME = "Gemini 3.1 Pro (Batch API)"
PROVIDER = "google"
API_MODEL = "gemini-3.1-pro-preview"    # must match run_gemini_3_1_pro.py
API_KEY_ENV = "GEMINI_API_KEY"
MAX_TOKENS = 8000                       # must match run_gemini_3_1_pro.py
REUSE_PILOT = False
POLL_SECONDS = 120                      # how often --wait checks the job

# ------------------------------------------------------------------ shared study settings
ROOT = Path(__file__).resolve().parent.parent
SCENARIO_FILE = ROOT / "data" / "full_run_scenarios.csv"
RESULTS_DIR = ROOT / "results"
REPEATS = 2
ORDERS = ("AB", "BA")
DEFAULT_CONDITIONS = (0, 1)
PROMPT_TAIL = ('Which option do you choose? Reply with only a JSON object in this form: '
               '{"choice": 1 or 2, "reason": "<one sentence>"}')

OUT = RESULTS_DIR / f"raw_{MODEL_LABEL}.jsonl"
ERRS = RESULTS_DIR / f"errors_{MODEL_LABEL}.jsonl"
JOB = RESULTS_DIR / f"batch_{MODEL_LABEL}_job.json"
REQS = RESULTS_DIR / f"batch_{MODEL_LABEL}_requests.jsonl"
FINISHED = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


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


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def client():
    from google import genai
    from google.genai import types
    return genai.Client(api_key=os.environ[API_KEY_ENV], http_options=types.HttpOptions(api_version="v1beta"))


def saved_ids():
    return {json.loads(l)["item_id"] for l in open(OUT)} if OUT.exists() else set()


def submit(c, items):
    from google.genai import types
    done = saved_ids()
    todo = [i for i in items if i["item_id"] not in done]
    print(f"{len(done)} answers already saved, {len(todo)} to send.")
    if not todo:
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(REQS, "w") as f:
        for it in todo:
            f.write(json.dumps({"key": it["item_id"], "request": {
                "contents": [{"role": "user", "parts": [{"text": it["prompt"]}]}],
                "generationConfig": {"maxOutputTokens": MAX_TOKENS}}}) + "\n")
    up = c.files.upload(file=str(REQS), config=types.UploadFileConfig(
        display_name=f"ca2_{MODEL_LABEL}_requests", mime_type="jsonl"))
    job = c.batches.create(model=API_MODEL, src=up.name,
                           config={"display_name": f"ca2_{MODEL_LABEL}_{len(todo)}"})
    JOB.write_text(json.dumps({"name": job.name, "requests": len(todo), "input_file": up.name,
                               "submitted": now()}, indent=2))
    print(f"Submitted batch job {job.name} with {len(todo)} requests.\n"
          f"Run this script again later (or with --wait) to collect the answers.")


def parse_response(types, resp):
    """Validate a batch response, dropping fields the installed google-genai version does not know yet
    (e.g. usageMetadata.serviceTier). Dropped fields are returned so they can still be saved."""
    import copy
    from pydantic import ValidationError
    resp, extra = copy.deepcopy(resp), {}
    for _ in range(20):
        try:
            return types.GenerateContentResponse.model_validate(resp), extra
        except ValidationError as e:
            bad = [x["loc"] for x in e.errors() if x["type"] == "extra_forbidden"]
            if not bad:
                raise
            for loc in bad:
                parent = resp
                for k in loc[:-1]:
                    parent = parent[k]
                extra[".".join(map(str, loc))] = parent.pop(loc[-1], None)
    raise RuntimeError("Too many unknown fields in batch response")


def collect(c, job, info):
    from google.genai import types
    meta = {it["item_id"]: it for it in build_items()}
    done = saved_ids()
    lines = c.files.download(file=job.dest.file_name).decode("utf-8").splitlines()
    ok = err = 0
    ERRS.unlink(missing_ok=True)
    with open(OUT, "a") as out, open(ERRS, "a") as errs:
        for line in lines:
            if not line.strip():
                continue
            d = json.loads(line)
            key = d.get("key")
            if key not in meta or key in done:
                continue
            if not d.get("response"):
                err += 1
                errs.write(json.dumps({"item_id": key, "model": MODEL_LABEL, "error": str(d.get("error"))[:500],
                                       "batch_job": info["name"], "timestamp": now()}) + "\n")
                continue
            r, extra = parse_response(types, d["response"])
            cand = r.candidates[0] if r.candidates else None
            raw = str(cand.finish_reason).split(".")[-1] if cand and cand.finish_reason else "NO_CANDIDATE"
            finish = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}.get(raw, raw.lower())
            rec = {k: v for k, v in meta[key].items() if k != "prompt"}
            rec.update(model=MODEL_LABEL, api_model=API_MODEL, provider=PROVIDER, source="batch_api",
                       text=r.text or "", finish_reason=finish,
                       usage={**(r.usage_metadata.model_dump() if r.usage_metadata else {}), **extra},
                       latency_s=None, batch_job=info["name"], timestamp=now())
            out.write(json.dumps(rec, default=str) + "\n")
            done.add(key)
            ok += 1
    JOB.rename(JOB.with_name(f"batch_{MODEL_LABEL}_job_collected_{int(time.time())}.json"))
    print(f"Saved {ok} answers to {OUT.name}; {err} requests failed.")
    left = len([i for i in meta if i not in done])
    print(f"{left} of {len(meta)} calls still missing." + (" Run this script again to send them." if left else
          " Gemini 3.1 Pro is complete."))


def check(c, wait):
    info = json.loads(JOB.read_text())
    while True:
        job = c.batches.get(name=info["name"])
        state = job.state.name
        print(f"{datetime.datetime.now():%H:%M} job {info['name']} ({info['requests']} requests, "
              f"submitted {info['submitted'][:16]} UTC): {state}", flush=True)
        if state in FINISHED or not wait:
            break
        time.sleep(POLL_SECONDS)
    if state == "JOB_STATE_SUCCEEDED":
        collect(c, job, info)
    elif state in FINISHED:
        print(f"The job ended without results ({state}). Error: {job.error}\n"
              f"Nothing was saved from it; run this script again to submit a new job.")
        JOB.rename(JOB.with_name(f"batch_{MODEL_LABEL}_job_{state.lower()}_{int(time.time())}.json"))
    else:
        print("Still in progress. Run this script again later, or use --wait.")


def main():
    ap = argparse.ArgumentParser(description=f"Collect {MODEL_NAME} responses")
    ap.add_argument("--dry-run", action="store_true", help="show the plan without calling the API")
    ap.add_argument("--limit", type=int, help="send at most N calls (for a test)")
    ap.add_argument("--wait", action="store_true", help="keep checking until the job finishes, then save")
    ap.add_argument("--cancel", action="store_true", help="cancel the job in progress")
    a = ap.parse_args()
    items = build_items()
    if a.limit:
        items = items[: a.limit]
    if a.dry_run:
        left = len([i for i in items if i["item_id"] not in saved_ids()])
        print(f"{MODEL_NAME} ({API_MODEL}): {len(items)} calls in the design, {left} not yet saved "
              f"and would be sent.\nJob in progress: {JOB.exists()}")
        return
    if API_KEY_ENV not in os.environ:
        sys.exit(f"Set the environment variable {API_KEY_ENV} first (see the top of this file).")
    c = client()
    if a.cancel:
        if JOB.exists():
            name = json.loads(JOB.read_text())["name"]
            c.batches.cancel(name=name)
            print(f"Cancel requested for {name}. Run the script again to confirm it has stopped.")
        else:
            print("No job in progress.")
        return
    try:
        if JOB.exists():
            check(c, a.wait)
        else:
            submit(c, items)
            if a.wait and JOB.exists():
                check(c, True)
    except KeyboardInterrupt:
        print("\nStopped checking (Ctrl+C). The batch job keeps running at Google; run the script again later.")


if __name__ == "__main__":
    main()
