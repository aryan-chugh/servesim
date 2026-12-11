"""Turn a finished run into the numbers an operator cares about."""

import math


def percentile(values, q):
    """Nearest-rank percentile; 0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def ttft(state):
    """Time to first token."""
    return state.first - state.request.arrival


def tpot(state):
    """Mean time per output token after the first."""
    if state.request.output < 2:
        return 0.0
    return (state.finish - state.first) / (state.request.output - 1)


def attainment(result, slo_ttft, slo_tpot):
    """Share of requests that met both targets."""
    if not result.states:
        return 1.0
    good = sum(1 for s in result.states if ttft(s) <= slo_ttft and tpot(s) <= slo_tpot)
    return good / len(result.states)


def summarise(result, slo_ttft=1.0, slo_tpot=0.05):
    states = result.states
    tokens = sum(s.request.output for s in states)
    return {
        "ttft_p50": percentile([ttft(s) for s in states], 50),
        "ttft_p99": percentile([ttft(s) for s in states], 99),
        "tpot_p50": percentile([tpot(s) for s in states], 50),
        "tpot_p99": percentile([tpot(s) for s in states], 99),
        "pause_p99": percentile([s.max_gap for s in states], 99),
        "tokens_per_s": tokens / result.makespan if result.makespan else 0.0,
        "slo": attainment(result, slo_ttft, slo_tpot),
        "preemptions": result.preemptions,
    }
