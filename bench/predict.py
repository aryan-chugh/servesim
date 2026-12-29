"""Write down what the frozen timing model expects, BEFORE the holdout runs on the real server.

    python bench/predict.py bench/results/cost.json
"""

import datetime
import json
import pathlib
import sys

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))

import plan  # noqa: E402
from servesim.engine import CostModel, simulate  # noqa: E402
from servesim.metrics import percentile, tpot, ttft  # noqa: E402
from servesim.workload import synthetic  # noqa: E402

cost = CostModel(**json.loads(pathlib.Path(sys.argv[1]).read_text()))
lines = [f"# Predictions for the holdout, written {datetime.datetime.now():%Y-%m-%d %H:%M}", "",
         "The model was frozen before the holdout ran. All times are in milliseconds.", "",
         "| run | policy | TTFT mean | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | pause p99 |",
         "|---|---|---|---|---|---|---|---|"]
for name, role, share, seed, median, burstiness in plan.HOLDOUT:
    if role == "repeat":
        continue
    rate = share * plan.MAXIMUM
    requests = synthetic(plan.count_for(rate, 300.0), rate, seed=seed, prompt_median=median,
                         burstiness=burstiness)
    for policy in ("chunked", "short-prompt-first") if role == "policy" else ("chunked",):
        states = simulate(requests, policy, cost, kv_capacity=309808).states
        first = [ttft(s) for s in states]
        later = [tpot(s) for s in states]
        numbers = [sum(first) / len(first), percentile(first, 50), percentile(first, 99),
                   percentile(later, 50), percentile(later, 99),
                   percentile([s.max_gap for s in states], 99)]
        lines.append(f"| {name} | {policy} | " + " | ".join(f"{v * 1000:.0f}" for v in numbers) + " |")
(here / "PREDICTION_HOLDOUT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
