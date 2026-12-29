"""The simulated model server.

One model replica runs in steps. Each step reads some prompt tokens (prefill), writes one token
for each request that is already generating (decode), or both. How long a step takes comes from
a linear cost model. The memory that holds each request's tokens (the KV cache) is limited.
"""

from collections import deque
from dataclasses import dataclass

from .policies import POLICIES


@dataclass(frozen=True)
class CostModel:
    """Step time = base + prefill * prompt tokens read + decode * requests generating,
    plus prefill_step once if the step reads any prompt at all,
    plus context * the tokens those generating requests look back over,
    plus depth * (prompt tokens read * how far into their prompt they are).

    The last two matter because every new token attends to all the tokens before it: reading the
    end of a long prompt costs far more than reading its start.

    The defaults are round placeholder values for a mid-sized model, not measurements.
    bench/fit.py works them out from a real server.
    """
    base: float = 0.008
    prefill: float = 0.00006
    decode: float = 0.00015
    prefill_step: float = 0.0
    context: float = 0.0
    depth: float = 0.0

    def step(self, prefill_tokens, decoding, context_tokens=0, read_depth=0.0):
        fixed = self.base + (self.prefill_step if prefill_tokens else 0.0)
        reading = self.prefill * prefill_tokens + self.depth * read_depth
        writing = self.decode * decoding + self.context * context_tokens
        return fixed + reading + writing


class State:
    """One request while it is inside the server."""

    __slots__ = ("request", "index", "target", "done", "steps", "generated", "first", "last",
                 "finish", "max_gap", "preemptions")

    def __init__(self, index, request):
        self.request = request
        self.index = index
        self.target = request.prompt  # tokens to prefill; grows if the request is preempted
        self.done = 0                 # tokens prefilled so far
        self.steps = 0                # decode steps since the last prefill finished
        self.generated = 0
        self.first = self.last = self.finish = None
        self.max_gap = 0.0
        self.preemptions = 0

    @property
    def reading(self):
        return self.done < self.target

    @property
    def finished(self):
        return self.generated >= self.request.output

    @property
    def reserved(self):
        """KV cache tokens set aside for this request."""
        return self.target + self.steps

    def emit(self, now):
        if self.first is None:
            self.first = now
        else:
            self.max_gap = max(self.max_gap, now - self.last)
        self.last = now
        self.generated += 1
        if self.finished:
            self.finish = now

    def preempt(self):
        """Throw away this request's cache. It must read its prompt and its own output again."""
        self.target = self.request.prompt + self.generated
        self.done = 0
        self.steps = 0
        self.preemptions += 1


@dataclass
class Result:
    states: list
    makespan: float
    steps: int
    peak_kv: int
    preemptions: int


def simulate(requests, policy="chunked", cost=CostModel(), kv_capacity=32000, max_batch=128,
             chunk=512, max_prefill=4096):
    """Run every request to completion under one scheduling policy.

    kv_capacity: KV cache size in tokens.
    max_batch:   most requests running at once.
    chunk:       token budget of one step for the chunked policies (decodes count towards it).
    max_prefill: prompt tokens read in one step by the prefill-first policy.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {', '.join(POLICIES)}")
    if max_batch < 1 or chunk <= max_batch:
        raise ValueError("max_batch must be at least 1 and chunk must be larger than max_batch")
    for r in requests:
        if r.prompt + r.output > kv_capacity:
            raise ValueError(f"a request needs {r.prompt + r.output} tokens; the cache holds {kv_capacity}")

    plan = POLICIES[policy]
    states = [State(i, r) for i, r in enumerate(requests)]
    arrivals = deque(sorted(states, key=lambda s: (s.request.arrival, s.index)))
    waiting, running = [], []
    limits = {"kv_capacity": kv_capacity, "max_batch": max_batch, "chunk": chunk,
              "max_prefill": max_prefill}
    now, steps, peak, left = 0.0, 0, 0, len(states)

    while left:
        while arrivals and arrivals[0].request.arrival <= now:
            waiting.append(arrivals.popleft())
        if not running and not waiting:
            now = arrivals[0].request.arrival  # idle until the next request
            continue

        reads, decodes = plan(waiting, running, limits)
        if not reads and not decodes:
            raise RuntimeError("scheduler made no progress")  # would loop for ever

        now += cost.step(sum(tokens for _, tokens in reads), len(decodes),
                         sum(s.reserved for s in decodes),
                         sum(tokens * (s.done + tokens / 2) for s, tokens in reads))
        steps += 1
        for state in decodes:
            if not state.finished:  # static batches keep finished requests as padding
                state.steps += 1
                state.emit(now)
        for state, tokens in reads:
            state.done += tokens
            if not state.reading:
                state.emit(now)
        peak = max(peak, sum(s.reserved for s in running))

        if policy == "static":
            # A static batch leaves together, once its slowest member is done.
            if all(s.finished for s in running):
                left -= len(running)
                running.clear()
        else:
            still = [s for s in running if not s.finished]
            left -= len(running) - len(still)
            running[:] = still

    return Result(states, now, steps, peak, sum(s.preemptions for s in states))
