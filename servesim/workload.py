"""Where requests come from: a synthetic generator or a recorded trace."""

import csv
import datetime as dt
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    arrival: float  # seconds from the start of the run
    prompt: int     # tokens to read
    output: int     # tokens to write


def synthetic(count, rate, seed=0, burstiness=1.0, prompt_median=500, output_median=150,
              sigma=0.8, max_prompt=8000, max_output=1500):
    """Random requests with log-normal lengths.

    `rate` is the mean arrivals per second. `burstiness` is the coefficient of variation of the
    gaps between arrivals: 1.0 gives a Poisson process, larger values give bursts.
    """
    if count < 0 or rate <= 0 or burstiness <= 0:
        raise ValueError("count must be >= 0, rate and burstiness must be positive")
    # Separate streams, so that changing the rate keeps the same request lengths.
    gaps = random.Random(f"gaps-{seed}")
    sizes = random.Random(f"sizes-{seed}")
    shape = 1.0 / burstiness ** 2
    clock, requests = 0.0, []
    for _ in range(count):
        clock += gaps.gammavariate(shape, 1.0 / (shape * rate))
        prompt = _length(sizes, prompt_median, sigma, max_prompt)
        output = _length(sizes, output_median, sigma, max_output)
        requests.append(Request(clock, prompt, output))
    return requests


def _length(rng, median, sigma, cap):
    return min(cap, max(1, round(rng.lognormvariate(math.log(median), sigma))))


def load_trace(path, limit=None, speedup=1.0):
    """Read a CSV with the columns TIMESTAMP, ContextTokens, GeneratedTokens.

    This is the layout of the public Azure LLM inference traces. TIMESTAMP may be a number of
    seconds or a date-time. `speedup` compresses the gaps to raise the load.
    """
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            prompt, output = int(row["ContextTokens"]), int(row["GeneratedTokens"])
            if prompt > 0 and output > 0:
                rows.append((_seconds(row["TIMESTAMP"]), prompt, output))
    rows.sort()
    rows = rows[:limit]
    if not rows:
        return []
    start = rows[0][0]
    return [Request((when - start) / speedup, prompt, output) for when, prompt, output in rows]


def _seconds(text):
    try:
        return float(text)
    except ValueError:
        pass
    date, _, fraction = text.strip().replace("T", " ").partition(".")
    moment = dt.datetime.strptime(date, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
    digits = "".join(ch for ch in fraction.split("+")[0] if ch.isdigit())
    return moment.timestamp() + (float("0." + digits) if digits else 0.0)
