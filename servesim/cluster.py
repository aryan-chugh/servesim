"""Several replicas behind a router.

The router sees each request once, when it arrives, and sends it to one replica for good. Every
replica then runs the ordinary single-replica simulation on the requests it was given.
"""

import random

from .engine import CostModel, Result, simulate


def round_robin(requests, replicas, seed=0):
    """Replica i gets requests i, i + replicas, i + 2 * replicas, ..."""
    return [i % replicas for i, _ in enumerate(requests)]


def random_choice(requests, replicas, seed=0):
    rng = random.Random(f"router-{seed}")
    return [rng.randrange(replicas) for _ in requests]


def least_work(requests, replicas, seed=0):
    """Send each request to the replica that has been given the fewest tokens so far.

    The router knows each request's prompt and output length, so treat this as a bound on what a
    load-aware router can do, in the way shortest-first is for scheduling.
    """
    given = [0] * replicas
    choice = []
    for r in sorted(range(len(requests)), key=lambda i: (requests[i].arrival, i)):
        target = min(range(replicas), key=lambda k: (given[k], k))
        given[target] += requests[r].prompt + requests[r].output
        choice.append((r, target))
    out = [0] * len(requests)
    for r, target in choice:
        out[r] = target
    return out


ROUTERS = {"round-robin": round_robin, "random": random_choice, "least-work": least_work}


def simulate_cluster(requests, policy="chunked", replicas=1, router="round-robin",
                     cost=CostModel(), seed=0, **limits):
    """Run the requests on `replicas` identical servers and merge the results.

    `limits` are the keyword arguments of `simulate` (kv_capacity, max_batch, chunk, ...).
    """
    if replicas < 1:
        raise ValueError("replicas must be at least 1")
    if router not in ROUTERS:
        raise ValueError(f"unknown router {router!r}; choose from {', '.join(ROUTERS)}")
    where = ROUTERS[router](requests, replicas, seed)
    runs = [simulate([r for r, w in zip(requests, where) if w == k], policy, cost, **limits)
            for k in range(replicas)]
    return Result(
        states=[s for run in runs for s in run.states],
        makespan=max(run.makespan for run in runs),
        steps=sum(run.steps for run in runs),
        peak_kv=max(run.peak_kv for run in runs),
        preemptions=sum(run.preemptions for run in runs),
    )
