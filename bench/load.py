"""Send traffic to a running vLLM server and record what each request experienced.

The requests come from servesim's own generator, so the simulator can later replay exactly the same
ones. Runs marked "calibrate" are used to fit the timing model; runs marked "test" are never used
for fitting, so they show how well the simulator predicts traffic it has not seen.
"""

import argparse
import asyncio
import json
import random
import time

import aiohttp

from servesim.workload import synthetic

import plan

# (name, role, load as a share of the measured maximum, seed, median prompt length)
RUNS = [
    ("cal-low", "calibrate", 0.30, 1, 500),
    ("cal-mid", "calibrate", 0.60, 2, 500),
    ("cal-high", "calibrate", 0.90, 3, 500),
    ("test-low", "test", 0.45, 11, 500),
    ("test-mid", "test", 0.75, 12, 500),
    ("test-full", "test", 1.00, 13, 500),
    ("test-long-prompts", "test", 0.45, 14, 1200),
]
# Heavy load, sent once to the default server and once to the priority server.
POLICY_RUNS = [
    ("load-90", "policy", 0.90, 21, 500),
    ("load-110", "policy", 1.10, 22, 500),
]


def aged_priority(arrival, prompt):
    """Same rule as servesim.policies.aged_priority: smaller goes first."""
    return round(arrival * 1000) + prompt


async def one(session, args, t0, arrival, prompt_ids, output):
    await asyncio.sleep(max(0.0, t0 + arrival - time.monotonic()))
    record = {"sent": time.monotonic() - t0, "first": None, "done": None, "max_gap": 0.0,
              "tokens": 0, "error": None}
    body = {"model": args.model, "prompt": prompt_ids, "max_tokens": output, "temperature": 0.0,
            "ignore_eos": True, "stream": True}
    if args.policy == "short-prompt-first":
        body["priority"] = aged_priority(arrival, len(prompt_ids))
    last = None
    try:
        async with session.post(f"{args.url}/v1/completions", json=body) as reply:
            if reply.status != 200:
                record["error"] = f"{reply.status}: {(await reply.text())[:200]}"
                return record
            async for line in reply.content:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                if not json.loads(line[6:]).get("choices"):
                    continue
                now = time.monotonic() - t0
                if record["first"] is None:
                    record["first"] = now
                else:
                    record["max_gap"] = max(record["max_gap"], now - last)
                last = now
                record["tokens"] += 1
        record["done"] = last
    except Exception as error:  # keep going: one failed request must not lose the whole run
        record["error"] = repr(error)[:200]
    return record


async def run(session, args, requests, seed):
    ids = random.Random(seed)
    prompts = [[ids.randrange(1000, 30000) for _ in range(r.prompt)] for r in requests]
    t0 = time.monotonic() + 1.0
    records = await asyncio.gather(*[
        one(session, args, t0, r.arrival, p, r.output) for r, p in zip(requests, prompts)])
    for record, r in zip(records, requests):
        record.update(arrival=r.arrival, prompt=r.prompt, output=r.output)
    return t0, time.monotonic(), records


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=300.0, help="length of each run")
    parser.add_argument("--probe", type=int, default=400, help="requests in the burst that finds the maximum")
    parser.add_argument("--runs", type=int, default=len(RUNS))
    parser.add_argument("--policy", default="chunked", choices=["chunked", "short-prompt-first"],
                        help="what the server is running; chunked is vLLM's default order")
    parser.add_argument("--maximum", type=float, help="known maximum: skip the probe, do POLICY_RUNS only")
    parser.add_argument("--holdout", action="store_true", help="send the traffic listed in plan.py")
    args = parser.parse_args()

    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        await run(session, args, synthetic(8, 100.0, seed=99), 99)  # warm-up, thrown away

        if args.holdout:
            maximum = plan.MAXIMUM
            todo = [r for r in plan.HOLDOUT if args.policy == "chunked" or r[1] == "policy"]
        elif args.maximum:
            maximum, todo = args.maximum, POLICY_RUNS
        else:
            # Find the maximum: throw many requests at once and see how fast they finish.
            burst = synthetic(args.probe, 1000.0, seed=98)
            t0, end, records = await run(session, args, burst, 98)
            maximum = len(burst) / (end - t0)
            todo = RUNS[:args.runs] + POLICY_RUNS
            print(f"maximum throughput about {maximum:.2f} requests/s", flush=True)

        result = {"maximum": maximum, "runs": []}
        for name, role, share, seed, median, *rest in todo:
            rate = share * maximum
            count = plan.count_for(rate, args.seconds)
            requests = synthetic(count, rate, seed=seed, prompt_median=median,
                                 burstiness=rest[0] if rest else 1.0)
            t0, end, records = await run(session, args, requests, seed)
            failed = sum(1 for r in records if r["error"])
            short = sum(1 for r in records if not r["error"] and r["tokens"] != r["output"])
            print(f"{name}: {count} requests at {rate:.2f}/s, {end - t0:.0f}s, "
                  f"{failed} failed, {short} with an unexpected token count", flush=True)
            result["runs"].append({"name": name, "role": role, "rate": rate, "seed": seed,
                                   "policy": args.policy,
                                   "start": t0, "end": end, "requests": records})
            with open(args.out, "w") as handle:  # save after every run
                json.dump(result, handle)


if __name__ == "__main__":
    asyncio.run(main())
