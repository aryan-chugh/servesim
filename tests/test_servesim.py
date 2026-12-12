import os
import tempfile
import unittest

from servesim import ROUTERS, CostModel, Request, load_trace, simulate, simulate_cluster, synthetic
from servesim.metrics import percentile, summarise, tpot, ttft
from servesim.policies import POLICIES


class Timing(unittest.TestCase):
    def test_one_request_matches_hand_calculation(self):
        cost = CostModel(base=0.01, prefill=0.001, decode=0.002)
        for policy in POLICIES:
            state = simulate([Request(0.0, 100, 3)], policy, cost).states[0]
            self.assertAlmostEqual(ttft(state), 0.01 + 100 * 0.001, msg=policy)
            self.assertAlmostEqual(state.finish, 0.11 + 2 * (0.01 + 0.002), msg=policy)
            self.assertAlmostEqual(tpot(state), 0.012, msg=policy)

    def test_server_waits_for_a_late_arrival(self):
        cost = CostModel(base=0.5, prefill=0, decode=0)
        state = simulate([Request(10.0, 5, 1)], cost=cost).states[0]
        self.assertAlmostEqual(state.finish, 10.5)

    def test_matches_queueing_theory(self):
        """One request at a time with a fixed service time is an M/D/1 queue, whose mean wait is
        rho * S / (2 * (1 - rho)) (Pollaczek-Khinchine)."""
        service, rate = 0.1, 7.0
        rho = rate * service
        requests = synthetic(60000, rate, seed=3, prompt_median=1, output_median=1, sigma=0.0)
        result = simulate(requests, "prefill-first", CostModel(base=service, prefill=0, decode=0),
                          max_batch=1, chunk=2)
        waits = [ttft(s) - service for s in result.states]
        expected = rho * service / (2 * (1 - rho))
        self.assertAlmostEqual(sum(waits) / len(waits), expected, delta=0.05 * expected)


class Memory(unittest.TestCase):
    def setUp(self):
        self.requests = synthetic(300, 20.0, seed=1, prompt_median=200, output_median=100,
                                  max_prompt=600, max_output=300)

    def test_every_request_finishes_within_the_cache(self):
        for policy in POLICIES:
            result = simulate(self.requests, policy, kv_capacity=3000, max_batch=32, chunk=128)
            self.assertLessEqual(result.peak_kv, 3000, policy)
            for state in result.states:
                self.assertEqual(state.generated, state.request.output, policy)
                self.assertGreaterEqual(state.first, state.request.arrival, policy)
                self.assertGreaterEqual(state.finish, state.first, policy)

    def test_a_small_cache_forces_evictions(self):
        for policy in ("prefill-first", "chunked"):
            result = simulate(self.requests, policy, kv_capacity=3000, max_batch=32, chunk=128)
            self.assertGreater(result.preemptions, 0, policy)

    def test_static_batches_never_evict(self):
        result = simulate(self.requests, "static", kv_capacity=3000, max_batch=32, chunk=128)
        self.assertEqual(result.preemptions, 0)

    def test_a_request_bigger_than_the_cache_is_refused(self):
        with self.assertRaises(ValueError):
            simulate([Request(0.0, 900, 200)], kv_capacity=1000)


class Policies(unittest.TestCase):
    def test_chunking_shortens_the_pause_a_long_prompt_causes(self):
        cost = CostModel(base=0.001, prefill=0.001, decode=0.0)
        requests = [Request(0.0, 10, 200), Request(0.05, 5000, 5)]
        pause = {p: simulate(requests, p, cost, chunk=256).states[0].max_gap
                 for p in ("prefill-first", "chunked")}
        self.assertGreater(pause["prefill-first"], 4.9)   # the whole prompt is read in one step
        self.assertLess(pause["chunked"], 0.3)            # at most one chunk at a time

    def test_continuous_batching_beats_static(self):
        requests = synthetic(500, 8.0, seed=2)
        speed = {p: summarise(simulate(requests, p))["tokens_per_s"] for p in ("static", "chunked")}
        self.assertGreater(speed["chunked"], speed["static"])

    def test_same_seed_same_result(self):
        first = simulate(synthetic(200, 5.0, seed=9))
        again = simulate(synthetic(200, 5.0, seed=9))
        self.assertEqual([s.finish for s in first.states], [s.finish for s in again.states])


class Cluster(unittest.TestCase):
    def setUp(self):
        self.requests = synthetic(400, 12.0, seed=2)

    def test_one_replica_is_the_plain_simulation(self):
        plain = simulate(self.requests, "chunked")
        one = simulate_cluster(self.requests, "chunked", replicas=1)
        self.assertEqual([ttft(s) for s in plain.states], [ttft(s) for s in one.states])

    def test_every_request_finishes_under_every_router(self):
        for router in ROUTERS:
            result = simulate_cluster(self.requests, "chunked", replicas=3, router=router)
            self.assertEqual(len(result.states), len(self.requests), msg=router)
            self.assertTrue(all(s.finished for s in result.states), msg=router)

    def test_round_robin_splits_evenly(self):
        where = ROUTERS["round-robin"](self.requests, 4)
        self.assertEqual([where.count(k) for k in range(4)], [100] * 4)

    def test_least_work_balances_tokens_better_than_random(self):
        def spread(router):
            where = ROUTERS[router](self.requests, 4, 0)
            load = [sum(r.prompt + r.output for r, w in zip(self.requests, where) if w == k)
                    for k in range(4)]
            return max(load) - min(load)
        self.assertLess(spread("least-work"), spread("random"))

    def test_more_replicas_cut_waiting(self):
        heavy = synthetic(600, 14.0, seed=5)
        one = summarise(simulate_cluster(heavy, "chunked", replicas=1))["ttft_p99"]
        three = summarise(simulate_cluster(heavy, "chunked", replicas=3, router="least-work"))["ttft_p99"]
        self.assertLess(three, one)


class Inputs(unittest.TestCase):
    def test_rate_changes_gaps_but_not_lengths(self):
        slow, fast = synthetic(50, 1.0, seed=4), synthetic(50, 10.0, seed=4)
        self.assertEqual([(r.prompt, r.output) for r in slow], [(r.prompt, r.output) for r in fast])
        self.assertAlmostEqual(slow[-1].arrival, 10 * fast[-1].arrival)

    def test_trace_with_dates(self):
        text = ("TIMESTAMP,ContextTokens,GeneratedTokens\n"
                "2023-11-16 18:17:04.5000000,20,2\n"
                "2023-11-16 18:17:03.0000000,10,1\n"
                "2023-11-16 18:17:05.0000000,0,5\n")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.csv")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            self.assertEqual(load_trace(path), [Request(0.0, 10, 1), Request(1.5, 20, 2)])

    def test_percentile(self):
        self.assertEqual(percentile(list(range(1, 101)), 99), 99)
        self.assertEqual(percentile([], 50), 0.0)


if __name__ == "__main__":
    unittest.main()
