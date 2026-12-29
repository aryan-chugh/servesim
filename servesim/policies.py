"""Scheduling policies.

A policy is called once per step with the waiting and running requests. It may move requests from
waiting to running (or back), and returns what the step does:
    reads   - list of (request, prompt tokens to read now)
    decodes - list of requests that each produce one token
"""


def static(waiting, running, limits):
    """Start a batch only when the server is empty; the whole batch finishes before the next."""
    if not running:
        reserved = 0
        while waiting and len(running) < limits["max_batch"]:
            need = waiting[0].request.prompt + waiting[0].request.output
            if reserved + need > limits["kv_capacity"]:
                break  # memory for the full answer is set aside, so nothing is ever evicted
            reserved += need
            running.append(waiting.pop(0))
        return [(s, s.target) for s in running], []
    return [], list(running)


def prefill_first(waiting, running, limits):
    """Continuous batching: new requests join at once, and reading prompts goes first."""
    evicted = _make_room(waiting, running, limits)
    reads, budget = [], limits["max_prefill"]
    used = sum(s.reserved for s in running)
    # a preempted request that is already back in `running` still has to finish reading
    for state in running:
        if state.reading:
            reads.append((state, state.target - state.done))
            budget -= state.target - state.done
    while not evicted and waiting and len(running) < limits["max_batch"]:
        state = waiting[0]
        if used + state.target > limits["kv_capacity"] or (reads and state.target > budget):
            break
        used += state.target
        budget -= state.target
        running.append(waiting.pop(0))
        reads.append((state, state.target))
    if reads:
        return reads, []  # decoding pauses while prompts are read
    return [], [s for s in running if not s.reading]


def chunked(waiting, running, limits):
    """Chunked prefill: every step decodes, and fills the rest of its budget with prompt pieces."""
    return _chunked(waiting, running, limits)


def shortest_first(waiting, running, limits):
    """Chunked prefill, but admit the request with the least work left. It knows output lengths in
    advance, which a real server does not, so read it as a bound rather than an option."""
    waiting.sort(key=lambda s: (s.target + s.request.output - s.generated, s.index))
    return _chunked(waiting, running, limits)


AGING = 1000  # one second of waiting is worth this many prompt tokens


def aged_priority(arrival, prompt):
    """Smaller goes first. Short prompts jump the queue, but only by so much: a request that arrived
    t seconds earlier beats one whose prompt is up to AGING * t tokens shorter, so none starves."""
    return round(arrival * AGING) + prompt


def short_prompt_first(waiting, running, limits):
    """Chunked prefill, admitting by aged_priority. Unlike shortest-first it uses only what a real
    server knows on arrival: the prompt's length."""
    waiting.sort(key=lambda s: (aged_priority(s.request.arrival, s.request.prompt), s.index))
    return _chunked(waiting, running, limits)


def _chunked(waiting, running, limits):
    evicted = _make_room(waiting, running, limits)
    decodes = [s for s in running if not s.reading]
    budget = limits["chunk"] - len(decodes)
    reads = []
    for state in running:
        if state.reading and budget > 0:
            tokens = min(budget, state.target - state.done)
            reads.append((state, tokens))
            budget -= tokens
    used = sum(s.reserved for s in running) + len(decodes)  # this step's tokens take room too
    while not evicted and waiting and budget > 0 and len(running) < limits["max_batch"]:
        state = waiting[0]
        if used + state.target > limits["kv_capacity"]:
            break
        used += state.target
        tokens = min(budget, state.target)
        budget -= tokens
        running.append(waiting.pop(0))
        reads.append((state, tokens))
    return reads, decodes


def _make_room(waiting, running, limits):
    """Before decoding, make sure every generating request can take one more token of memory.
    If not, evict the most recently admitted request and put it back at the head of the queue.
    Returns True if it did, so that the evicted request is not taken straight back."""
    evicted = False
    while len(running) > 1:
        used = sum(s.reserved for s in running)
        growth = sum(1 for s in running if not s.reading)
        if used + growth <= limits["kv_capacity"]:
            break
        victim = running.pop()
        victim.preempt()
        waiting.insert(0, victim)
        evicted = True
    return evicted


POLICIES = {
    "static": static,
    "prefill-first": prefill_first,
    "chunked": chunked,
    "shortest-first": shortest_first,
    "short-prompt-first": short_prompt_first,
}
