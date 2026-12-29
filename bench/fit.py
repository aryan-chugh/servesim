"""Fit servesim's timing model to the steps measured on the real GPU.

    python bench/fit.py RESULTS_FOLDER

The model is:  step time = base + prefill * prompt tokens read + decode * requests generating
               + prefill_step (once, if the step reads any prompt)
               + context * tokens the generating requests look back over
               + depth * (prompt tokens read * how far into their prompt they are)
Only the "calibrate" runs are used. The numbers are found by least squares: the values that make the
predicted step times closest to the measured ones.

The last two amounts are not in the step log. They are rebuilt from the client's records: the server
reads prompts in the order they arrived, and a request is generating between its first and last token.
This holds for the default (first come, first served) server with nothing evicted.
"""

import json
import pathlib
import sys

import numpy as np

NAMES = ("base", "prefill", "decode", "prefill_step", "context", "depth")


def load_steps(folder):
    """Each step as (start, duration, prefill tokens, requests decoding).

    When the engine is busy, the next step starts right away, and the time from one start to the
    next is what a request really waits (GPU work plus the engine's own overhead). After an idle
    gap we only have the step's own start-to-end time.
    """
    raw = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines() if line]
    steps = []
    for i, (start, end, prefill, decode) in enumerate(raw):
        busy = i + 1 < len(raw) and raw[i + 1][0] - end < 0.005
        steps.append((start, (raw[i + 1][0] if busy else end) - start, prefill, decode))
    return steps


def table_for(steps, run):
    """One row per step of a run: (duration, the six amounts the model multiplies)."""
    requests = sorted(run["requests"], key=lambda r: r["arrival"])
    if any(r["error"] for r in requests):
        sys.exit(f"{run['name']}: a request failed, so the prompt reading order cannot be rebuilt")
    starts = np.cumsum([0] + [r["prompt"] for r in requests])
    live = np.array([(r["first"], r["done"], r["prompt"], r["output"]) for r in requests], dtype=float)
    first, done, prompt, output = live.T
    rows, read = [], 0
    for start, duration, prefill, decode in steps:
        if not run["start"] <= start <= run["end"]:
            continue
        depth, at, left = 0.0, read, prefill
        while left > 0:
            i = int(np.searchsorted(starts, at, side="right")) - 1
            piece = min(left, int(starts[i + 1]) - at)
            depth += piece * (at - starts[i] + piece / 2)
            at, left = at + piece, left - piece
        read += prefill
        now = start - run["start"]
        on = (first <= now) & (now < done)
        context = np.sum(prompt[on] + output[on] * (now - first[on]) / (done[on] - first[on]))
        rows.append((duration, 1.0, prefill, decode, float(prefill > 0), context, depth))
    return rows


def solve(rows, columns):
    t = np.array(rows)
    y, x = t[:, 0], t[:, 1:][:, columns]
    keep = np.ones(len(y), dtype=bool)
    for _ in range(2):  # second pass leaves out the 1% of steps that were furthest off (hiccups)
        numbers = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
        error = np.abs(x @ numbers - y)
        keep = error <= np.quantile(error, 0.99)
    return numbers, x, y


def main():
    folder = pathlib.Path(sys.argv[1])
    runs = json.loads((folder / "runs.json").read_text())["runs"]
    steps = load_steps(folder)
    rows = [row for r in runs if r["role"] == "calibrate" for row in table_for(steps, r)]
    if len(rows) < 100:
        sys.exit(f"only {len(rows)} calibration steps: not enough to fit")
    print(f"{len(rows)} calibration steps")

    # The simple model is kept beside the full one, to show what the two extra terms buy.
    for file, columns in (("cost-simple.json", [0, 1, 2, 3]), ("cost.json", [0, 1, 2, 3, 4, 5])):
        numbers, x, y = solve(rows, columns)
        predicted = x @ numbers
        r2 = 1 - np.sum((y - predicted) ** 2) / np.sum((y - y.mean()) ** 2)
        cost = {NAMES[c]: float(v) for c, v in zip(columns, numbers)}
        print(f"\n{file}")
        for name, value in cost.items():
            print(f"  {name:13} {value * 1e6:12.3f} microseconds")
        print(f"  R^2 {r2:.3f}  (1.0 would mean the formula explains all the variation)")
        print(f"  typical error per step: {np.median(np.abs(y - predicted) / y):.1%}")
        (folder / file).write_text(json.dumps(cost))


if __name__ == "__main__":
    main()
