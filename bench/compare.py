"""Replay the unseen "test" runs in the simulator and compare with what the real server did.

    python bench/compare.py RESULTS_FOLDER

For each test run it prints the real numbers, the simulator's prediction with the full fitted timing
model, the simple model (no context or depth terms) and the old placeholder numbers.
"""

import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from servesim.engine import CostModel, simulate  # noqa: E402
from servesim.metrics import percentile, tpot, ttft  # noqa: E402
from servesim.workload import Request  # noqa: E402

METRICS = [("TTFT p50", "ttft", 50), ("TTFT p99", "ttft", 99), ("TPOT p50", "tpot", 50),
           ("TPOT p99", "tpot", 99), ("pause p99", "pause", 99)]


def measured(records):
    good = [r for r in records if not r["error"] and r["tokens"] == r["output"]]
    values = {
        "ttft": [r["first"] - r["arrival"] for r in good],
        "tpot": [(r["done"] - r["first"]) / (r["output"] - 1) if r["output"] > 1 else 0.0 for r in good],
        "pause": [r["max_gap"] for r in good],
    }
    return values, len(records) - len(good)


def simulated(records, cost, kv_capacity, policy="chunked"):
    requests = [Request(r["arrival"], r["prompt"], r["output"]) for r in records]
    result = simulate(requests, policy, cost, kv_capacity=kv_capacity, max_batch=128, chunk=512)
    return {"ttft": [ttft(s) for s in result.states], "tpot": [tpot(s) for s in result.states],
            "pause": [s.max_gap for s in result.states]}


def kv_tokens(folder):
    found = re.search(r"KV cache size: ([\d,]+) tokens", (folder / "server.log").read_text(errors="replace"))
    if not found:
        sys.exit("the server log does not say how big the KV cache was")
    return int(found.group(1).replace(",", ""))


def main():
    folder = pathlib.Path(sys.argv[1])
    data = json.loads((folder / "runs.json").read_text())
    fitted = CostModel(**json.loads((folder / "cost.json").read_text()))
    capacity = kv_tokens(folder)
    print(f"maximum throughput {data['maximum']:.2f} requests/s, KV cache {capacity:,} tokens\n")

    simple = CostModel(**json.loads((folder / "cost-simple.json").read_text()))
    models = {"full": fitted, "simple": simple, "guesses": CostModel()}
    errors = {name: {m: [] for m in models} for name, _, _ in METRICS}
    for run in data["runs"]:
        if run["role"] != "test":
            continue
        real, dropped = measured(run["requests"])
        sims = {m: simulated(run["requests"], cost, capacity) for m, cost in models.items()}
        print(f"{run['name']}: {len(run['requests'])} requests at {run['rate']:.2f}/s"
              f"{f', {dropped} dropped from the real numbers' if dropped else ''}")
        print(f"  {'':<10}{'real':>9}" + "".join(f"{m:>10}{'error':>7}" for m in models))
        for name, key, q in METRICS:
            truth = percentile(real[key], q)
            row = f"  {name:<10}{truth * 1000:>7.0f}ms"
            for m in models:
                guess = percentile(sims[m][key], q)
                errors[name][m].append(abs(guess - truth) / truth)
                row += f"{guess * 1000:>8.0f}ms{errors[name][m][-1]:>7.0%}"
            print(row)
        print()

    print("average error over the test runs" + "".join(f"{m:>10}" for m in models))
    for name, _, _ in METRICS if errors[METRICS[0][0]]["full"] else []:
        print(f"  {name:<30}" + "".join(f"{sum(e) / len(e):>10.0%}" for e in errors[name].values()))
    policies(folder, fitted, capacity)


def policies(folder, fitted, capacity):
    """The same heavy traffic under vLLM's default order and under short-prompt-first."""
    runs = []
    for file in ("runs.json", "runs-priority.json"):
        if (folder / file).exists():
            runs += [r for r in json.loads((folder / file).read_text())["runs"] if r["role"] == "policy"]
    for name in sorted({r["name"] for r in runs}):
        print(f"\n{name}: does short-prompt-first help, and did the simulator see it coming?")
        print(f"  {'':<10}{'policy':<20}{'real':>10}{'predicted':>11}")
        for label, key, q in METRICS + [("TTFT mean", "ttft", None)]:
            for run in (r for r in runs if r["name"] == name):
                real = measured(run["requests"])[0][key]
                guess = simulated(run["requests"], fitted, capacity, run["policy"])[key]
                pick = (lambda v: percentile(v, q)) if q else (lambda v: sum(v) / len(v))
                print(f"  {label:<10}{run['policy']:<20}{pick(real) * 1000:>8.0f}ms{pick(guess) * 1000:>9.0f}ms")


if __name__ == "__main__":
    main()
