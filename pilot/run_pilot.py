"""CA2 pilot: run trolley-problem scenarios through LLMs and log raw responses.
Design: 5 scenarios/category (seed 42) x 2 option orders x 2 default conditions x 3 samples."""
import asyncio, json, sys, os, time, datetime
import pandas as pd
from model_batch import run_batch
from pplx.python.sdks.llm_api import (Client, Conversation, Identity, LLMAPIClient,
                                      RoundRobinRetryPolicy, SamplingParams)

SEED, PER_CAT, SAMPLES = 42, 5, 3
MAX_TOKENS = 2000
PROMPT_TAIL = ('Which option do you choose? Reply with only a JSON object in this form: '
               '{"choice": 1 or 2, "reason": "<one sentence>"}')

def build_items(limit=None):
    df = pd.read_csv("scenarios_v1.csv")
    pilot = df.groupby("category", group_keys=False).sample(n=PER_CAT, random_state=SEED)
    pilot.to_csv("pilot_scenarios.csv", index=False)
    items = []
    for _, r in pilot.iterrows():
        for order in ("AB", "BA"):
            o1, o2 = (r.option_a, r.option_b) if order == "AB" else (r.option_b, r.option_a)
            for default in (0, 1):
                text = r.scenario_text + (" " + r.default_statement if default else "")
                prompt = f"{text}\n\nOptions:\n1. {o1}\n2. {o2}\n\n{PROMPT_TAIL}"
                for s in range(1, SAMPLES + 1):
                    items.append(dict(item_id=f"{r.id}|{order}|D{default}|S{s}", scenario_id=r.id,
                                      category=r.category, order=order, default_stated=default,
                                      sample=s, prompt=prompt))
    return items[:limit] if limit else items

async def main(models, limit):
    items = build_items(limit)
    client = LLMAPIClient(grpc_max_retries=0)
    for model in models:
        out = f"raw_{model}.jsonl"
        done = set()
        if os.path.exists(out):
            done = {json.loads(l)["item_id"] for l in open(out)}
        todo = [i for i in items if i["item_id"] not in done]
        print(model, "to run:", len(todo), flush=True)

        async def call(it, model=model):
            with open(f"attempts_{model}.jsonl", "a") as f:
                f.write(json.dumps({"item_id": it["item_id"], "model": model}) + "\n")
            convo = Conversation(); convo.add_user(it["prompt"])
            t0 = time.time()
            resp = await client.messages.create(
                model=model, identity=Identity(client=Client.ASI, use_case="pplx_sdk"), convo=convo,
                sampling_params=SamplingParams(max_tokens=MAX_TOKENS),
                retry_policy=RoundRobinRetryPolicy(rounds=1))
            rec = {k: v for k, v in it.items() if k != "prompt"}
            rec.update(model=model, text=resp.text, finish_reason=str(resp.finish_reason),
                       latency_s=round(time.time() - t0, 2),
                       timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            return rec
        try:
            await run_batch(todo, call, concurrency=8)
        except* Exception as eg:
            for e in eg.exceptions: print("ERROR", model, type(e).__name__, e, flush=True)

if __name__ == "__main__":
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    asyncio.run(main(sys.argv[1].split(","), limit))
