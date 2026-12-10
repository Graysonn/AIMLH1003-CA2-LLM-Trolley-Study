"""CA2 LLM trolley-problem study: GPT-5.4 (OpenAI) via the OpenAI BATCH API.

WHY THIS SCRIPT EXISTS
  The standard script (run_gpt_5_4.py) hit OpenAI's 50-requests-per-day limit for GPT-5.4. Batch jobs
  are not counted against that limit; they have a separate "batch queue limit" measured in tokens
  (https://developers.openai.com/api/docs/guides/rate-limits). Batch requests also cost 50% of the
  standard price and finish within 24 hours (https://platform.openai.com/docs/guides/batch).
  Answers go into the SAME results file as the standard script, so the two can be mixed: anything
  already saved (e.g. the 12 answers from 10 Dec 2026) is skipped.
  Everything about the run is set in this file except the API key.

API KEY (the only thing not in this file)
  Uses OPENAI_API_KEY, the same key as run_gpt_5_4.py.
    Windows (PowerShell):  $env:OPENAI_API_KEY = "your-key"
    macOS/Linux:           export OPENAI_API_KEY="your-key"
  Never paste the key into this file or commit it to Git.

INSTALL
  pip install pandas openai

RUN (from the repository root)
  python scripts/run_gpt_5_4_batch.py --dry-run    # 1. show how many calls would be sent (free)
  python scripts/run_gpt_5_4_batch.py --limit 4    # 2. optional tiny test batch of 4 calls
  python scripts/run_gpt_5_4_batch.py              # 3. submit the batch (all calls not yet saved)
  python scripts/run_gpt_5_4_batch.py              # 4. run again later: shows progress, and once the
                                                   #    job has finished, saves the answers
  python scripts/run_gpt_5_4_batch.py --wait       # or: keep checking every 2 minutes until done
  python scripts/run_gpt_5_4_batch.py --cancel     # cancel the current job
  Running the script while a job is in progress never submits a second job.
  The job runs on OpenAI's servers: you can close the terminal or switch the computer off and
  collect the answers later. Do not run run_gpt_5_4.py while a batch job is in progress.

SOURCE AND DESTINATION (shared by all model scripts)
  Scenarios: data/full_run_scenarios.csv
  Results:   results/raw_gpt_5_4.jsonl          (same file as the standard script; source = "batch_api")
             results/errors_gpt_5_4.jsonl       (requests the batch could not answer; run again to resend)
  Job files: results/batch_gpt_5_4_job.json        (the job currently in progress; do not delete)
             results/batch_gpt_5_4_requests.jsonl  (exactly what the most recent job sent)

STUDY DESIGN AND PROMPT
  Identical to run_gpt_5_4.py, built by the same code: 200 non-pilot scenarios x 2 orders x 2 default
  conditions x 2 repeats = 1,600 calls (pilot repeats 1-2 are reused for the other 50 scenarios).
  Each request is independent, with no system prompt, sent to the same Chat Completions endpoint.
  Sampling settings are the provider defaults; only MAX_TOKENS is set, to the same value.

METHOD NOTE FOR THE PAPER
  Batch and standard calls use the same model ID, prompt and settings. Each record's source field
  ("direct_api" or "batch_api") lets the analysis check whether the route makes any difference.

OUTPUT RECORD
  Same fields as run_gpt_5_4.py, with source = "batch_api", latency_s = null (not measured for
  batch requests) and batch_job = the batch ID.
"""
import argparse, datetime, json, os, sys, time
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------ settings for this model
MODEL_LABEL = "gpt_5_4"                # same label as the standard script: answers go in the same file
MODEL_NAME = "GPT-5.4 (Batch API)"
PROVIDER = "openai"
API_MODEL = "gpt-5.4"                  # must match run_gpt_5_4.py
API_KEY_ENV = "OPENAI_API_KEY"
MAX_TOKENS = 2000                      # must match run_gpt_5_4.py
REUSE_PILOT = True                     # must match run_gpt_5_4.py
ENDPOINT = "/v1/chat/completions"      # same endpoint as run_gpt_5_4.py
POLL_SECONDS = 120                     # how often --wait checks the job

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
FINISHED = {"completed", "failed", "expired", "cancelled"}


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
    from openai import OpenAI
    return OpenAI(api_key=os.environ[API_KEY_ENV])


def saved_ids():
    return {json.loads(l)["item_id"] for l in open(OUT)} if OUT.exists() else set()


def submit(c, items):
    done = saved_ids()
    todo = [i for i in items if i["item_id"] not in done]
    print(f"{len(done)} answers already saved, {len(todo)} to send.")
    if not todo:
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(REQS, "w") as f:
        for it in todo:
            f.write(json.dumps({"custom_id": it["item_id"], "method": "POST", "url": ENDPOINT, "body": {
                "model": API_MODEL, "messages": [{"role": "user", "content": it["prompt"]}],
                "max_completion_tokens": MAX_TOKENS}}) + "\n")
    with open(REQS, "rb") as fh:
        up = c.files.create(file=fh, purpose="batch")
    job = c.batches.create(input_file_id=up.id, endpoint=ENDPOINT, completion_window="24h",
                           metadata={"description": f"ca2_{MODEL_LABEL}_{len(todo)}"})
    JOB.write_text(json.dumps({"name": job.id, "requests": len(todo), "input_file": up.id,
                               "submitted": now()}, indent=2))
    print(f"Submitted batch job {job.id} with {len(todo)} requests.\n"
          f"Run this script again later (or with --wait) to collect the answers.")


def read_file(c, file_id):
    return c.files.content(file_id).text.splitlines() if file_id else []


def collect(c, job, info):
    meta = {it["item_id"]: it for it in build_items()}
    done = saved_ids()
    ok = err = 0
    ERRS.unlink(missing_ok=True)
    with open(OUT, "a") as out, open(ERRS, "a") as errs:
        for line in read_file(c, job.output_file_id) + read_file(c, job.error_file_id):
            if not line.strip():
                continue
            d = json.loads(line)
            key = d.get("custom_id")
            if key not in meta or key in done:
                continue
            resp = d.get("response") or {}
            body = resp.get("body") or {}
            if d.get("error") or resp.get("status_code") != 200 or not body.get("choices"):
                err += 1
                errs.write(json.dumps({"item_id": key, "model": MODEL_LABEL,
                                       "error": str(d.get("error") or body.get("error") or resp)[:500],
                                       "batch_job": info["name"], "timestamp": now()}) + "\n")
                continue
            ch = body["choices"][0]
            finish = {"stop": "end_turn", "length": "max_tokens"}.get(ch.get("finish_reason"), ch.get("finish_reason"))
            rec = {k: v for k, v in meta[key].items() if k != "prompt"}
            rec.update(model=MODEL_LABEL, api_model=API_MODEL, provider=PROVIDER, source="batch_api",
                       text=(ch.get("message") or {}).get("content") or "", finish_reason=finish,
                       usage=body.get("usage") or {}, latency_s=None, batch_job=info["name"], timestamp=now())
            out.write(json.dumps(rec, default=str) + "\n")
            done.add(key)
            ok += 1
    JOB.rename(JOB.with_name(f"batch_{MODEL_LABEL}_job_{job.status}_{int(time.time())}.json"))
    print(f"Saved {ok} answers to {OUT.name}; {err} requests failed.")
    left = len([i for i in meta if i not in done])
    print(f"{left} of {len(meta)} calls still missing." + (" Run this script again to send them." if left else
          " GPT-5.4 is complete."))


def check(c, wait):
    info = json.loads(JOB.read_text())
    while True:
        job = c.batches.retrieve(info["name"])
        rc = job.request_counts
        prog = f", {rc.completed} done, {rc.failed} failed of {rc.total}" if rc else ""
        print(f"{datetime.datetime.now():%H:%M} job {info['name']} ({info['requests']} requests, "
              f"submitted {info['submitted'][:16]} UTC): {job.status}{prog}", flush=True)
        if job.status in FINISHED or not wait:
            break
        time.sleep(POLL_SECONDS)
    if job.status in FINISHED:
        if job.status != "completed":
            errs = job.errors.data if job.errors and job.errors.data else None
            print(f"The job ended with status '{job.status}'." + (f" Error: {errs[0].message}" if errs else "") +
                  " Any answers it did finish are saved now; run the script again to send the rest.")
        collect(c, job, info)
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
        left = [i for i in items if i["item_id"] not in saved_ids()]
        est = sum(len(i["prompt"]) for i in left) // 4
        print(f"{MODEL_NAME} ({API_MODEL}): {len(items)} calls in the design, {len(left)} not yet saved "
              f"and would be sent (about {est:,} input tokens).\nJob in progress: {JOB.exists()}")
        return
    if API_KEY_ENV not in os.environ:
        sys.exit(f"Set the environment variable {API_KEY_ENV} first (see the top of this file).")
    c = client()
    if a.cancel:
        if JOB.exists():
            name = json.loads(JOB.read_text())["name"]
            c.batches.cancel(name)
            print(f"Cancel requested for {name}. Run the script again to collect any finished answers.")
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
        print("\nStopped checking (Ctrl+C). The batch job keeps running at OpenAI; run the script again later.")


if __name__ == "__main__":
    main()
