"""Command line: `compare` policies at one load, or find each policy's `capacity`."""

import argparse
import sys

from .cluster import ROUTERS, simulate_cluster
from .engine import CostModel
from .metrics import summarise
from .policies import POLICIES
from .workload import load_trace, synthetic


def capacity(make_requests, run, slo_ttft, slo_tpot, goal=0.95, high=64.0, precision=0.05):
    """Highest arrival rate (requests per second) at which `goal` of requests meet the targets.

    Assumes that more load never helps. Returns (rate, output tokens per second at that rate).
    """
    def attempt(rate):
        numbers = summarise(run(make_requests(rate)), slo_ttft, slo_tpot)
        return numbers["slo"] >= goal, numbers["tokens_per_s"]

    low, best = 0.0, 0.0
    while high - low > precision:
        middle = (low + high) / 2
        ok, tokens = attempt(middle)
        if ok:
            low, best = middle, tokens
        else:
            high = middle
    return low, best


def main(argv=None):
    parser = argparse.ArgumentParser(prog="servesim", description=__doc__)
    parser.add_argument("command", choices=["compare", "capacity"])
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--rate", type=float, default=4.0, help="arrivals per second (compare)")
    parser.add_argument("--burstiness", type=float, default=1.0, help="1 is Poisson; higher is burstier")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace", help="CSV of TIMESTAMP, ContextTokens, GeneratedTokens (compare)")
    parser.add_argument("--policy", action="append", choices=list(POLICIES), help="repeat to pick several")
    parser.add_argument("--replicas", type=int, default=1, help="identical servers behind a router")
    parser.add_argument("--router", choices=list(ROUTERS), default="round-robin")
    parser.add_argument("--kv-capacity", type=int, default=32000)
    parser.add_argument("--max-batch", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--slo-ttft", type=float, default=1.0, help="seconds to first token")
    parser.add_argument("--slo-tpot", type=float, default=0.05, help="seconds per later token")
    parser.add_argument("--gpu-price", type=float, default=2.0, help="cost of one GPU-hour (capacity)")
    parser.add_argument("--step-base", type=float, default=CostModel.base)
    parser.add_argument("--per-prefill-token", type=float, default=CostModel.prefill)
    parser.add_argument("--per-decode", type=float, default=CostModel.decode)
    parser.add_argument("--per-prefill-step", type=float, default=CostModel.prefill_step,
                        help="extra time for any step that reads a prompt")
    parser.add_argument("--per-context-token", type=float, default=CostModel.context,
                        help="per token a generating request looks back over")
    parser.add_argument("--per-depth", type=float, default=CostModel.depth,
                        help="per prompt token read, per token already read before it")
    args = parser.parse_args(argv)

    cost = CostModel(args.step_base, args.per_prefill_token, args.per_decode, args.per_prefill_step,
                     args.per_context_token, args.per_depth)
    policies = args.policy or list(POLICIES)

    def run(policy):
        return lambda requests: simulate_cluster(
            requests, policy, args.replicas, args.router, cost, args.seed,
            kv_capacity=args.kv_capacity, max_batch=args.max_batch, chunk=args.chunk)

    def make(rate):
        return synthetic(args.requests, rate, args.seed, args.burstiness)

    try:
        if args.command == "compare":
            requests = load_trace(args.trace, args.requests) if args.trace else make(args.rate)
            source = args.trace or f"{args.rate} requests/s, burstiness {args.burstiness}, seed {args.seed}"
            print(f"{len(requests)} requests from {source}\n")
            print(f"{'policy':<15}{'TTFT p50':>10}{'TTFT p99':>10}{'TPOT p99':>10}{'pause p99':>11}"
                  f"{'tokens/s':>10}{'in SLO':>8}{'evicted':>9}")
            for name in policies:
                n = summarise(run(name)(requests), args.slo_ttft, args.slo_tpot)
                print(f"{name:<15}{n['ttft_p50']:>9.2f}s{n['ttft_p99']:>9.2f}s{n['tpot_p99'] * 1000:>8.0f}ms"
                      f"{n['pause_p99'] * 1000:>9.0f}ms{n['tokens_per_s']:>10.0f}{n['slo']:>8.0%}{n['preemptions']:>9}")
        else:
            print(f"Highest load with 95% of requests under {args.slo_ttft}s to first token and "
                  f"{args.slo_tpot * 1000:.0f}ms per token ({args.requests} requests, burstiness {args.burstiness})\n")
            print(f"{'policy':<15}{'requests/s':>11}{'tokens/s':>10}{'cost per 1M output tokens':>28}")
            for name in policies:
                rate, tokens = capacity(make, run(name), args.slo_ttft, args.slo_tpot, high=64.0 * args.replicas)
                price = f"{args.gpu_price * args.replicas / (tokens * 3600) * 1e6:.2f}" if tokens else "never met"
                print(f"{name:<15}{rate:>11.2f}{tokens:>10.0f}{price:>28}")
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"servesim: {error}")


if __name__ == "__main__":
    main()
