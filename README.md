# servesim

A simulator for one question: **how should a server that runs a large language model order its work?**

Serving a model means juggling two kinds of work. Reading a new prompt (*prefill*) is a big burst.
Writing an answer (*decode*) is one token at a time, for many users at once. The scheduler decides
what goes into each step, with a limited amount of memory for the KV cache. servesim lets you try
scheduling policies on the same traffic in seconds, without a GPU.

Pure Python, no dependencies.

```
python -m servesim compare --rate 4          # all policies at 4 requests per second
python -m servesim capacity                  # highest load each policy can carry
python -m servesim compare --trace t.csv     # replay a trace (TIMESTAMP, ContextTokens, GeneratedTokens)
python -m servesim capacity --replicas 4 --router least-work   # a fleet behind a router
python -m unittest discover -s tests -t .    # tests
```

## Policies

| Name | What it does |
|---|---|
| `static` | Starts a batch when the server is empty and waits for all of it to finish |
| `prefill-first` | Continuous batching: new requests join at once, and decoding pauses while their prompts are read |
| `chunked` | Cuts prompts into pieces, so every step both decodes and reads a little ([Sarathi-Serve](https://arxiv.org/abs/2403.02310)) |
| `shortest-first` | `chunked`, admitting the shortest remaining job first. It knows answer lengths in advance, so treat it as a bound |

When the KV cache fills, the newest request is evicted and later reads its prompt and its output so
far again.

## Routers

With `--replicas N` the same traffic is spread over N identical servers, each running the chosen
scheduling policy. A router sees each request once, when it arrives, and sends it to one server for
good.

| Name | What it does |
|---|---|
| `round-robin` | Takes the servers in turn |
| `random` | Picks a server at random |
| `least-work` | Picks the server that has been given the fewest tokens so far. It knows lengths in advance, so treat it as a bound |

## What the simulation shows

2,000 requests per run, log-normal lengths (median 500 prompt and 150 output tokens), five random
seeds. *Pause* is a request's longest wait between two tokens. *Capacity* is the highest arrival rate
at which 95% of requests get a first token within 1 s and average under 50 ms per later token.

| Traffic | Policy | Capacity (requests/s) | 99th-percentile pause at 4 requests/s |
|---|---|---|---|
| Poisson | prefill-first | 6.4 to 7.2 | 405 to 686 ms |
| Poisson | chunked | 6.9 to 7.6 | 41 ms |
| Poisson | shortest-first | 7.4 to 7.9 | 41 ms |
| Bursty (CV 2) | prefill-first | 5.1 to 5.7 | 896 to 1173 ms |
| Bursty (CV 2) | chunked | 5.3 to 5.8 | 41 to 43 ms |
| Bursty (CV 2) | shortest-first | 6.5 to 7.1 | 42 to 43 ms |

- Chunking mainly buys smoothness: much shorter pauses for a small gain in capacity.
- The average time per token hides those pauses. At 4 requests/s `prefill-first` and `chunked` look
  alike on it, while their worst pauses differ by more than ten times.
- Shortest-first carries the most load but makes long requests wait. At 9 requests/s its 99th
  percentile time to first token passed two minutes.

**Read these as comparisons, not predictions.** The step-time model (8 ms, plus 0.06 ms per prompt
token read, plus 0.15 ms per generating request) uses placeholder values that have not been measured
on any hardware. Pass `--step-base`, `--per-prefill-token` and `--per-decode` to use your own.

### Across a fleet

`chunked` on bursty traffic (CV 2), same limits, seed 0, capacity as above and the GPU at 2 dollars an hour:

| Servers | Router | Capacity (requests/s) | Cost per 1M output tokens |
|---|---|---|---|
| 1 | n/a | 5.8 | 0.51 |
| 4 | round-robin | 27.6 | 0.47 |
| 4 | random | 28.0 | 0.46 |
| 4 | least-work | 30.8 | 0.43 |

Splitting a bursty stream smooths it, so each server sees gentler bursts than one server would.
Balancing by work adds a further 10% over taking turns.

## How it is checked

- With one request at a time and a fixed service time, the server is an M/D/1 queue. The simulated
  mean wait is within 5% of the Pollaczek-Khinchine formula.
- Single-request timings match hand calculations.
- Every policy finishes every request without exceeding the memory limit.
- One replica gives the same answer as the plain simulation, every router finishes every request, round-robin splits evenly, and `least-work` balances tokens better than `random`.

## Next

1. Measure step times on a real engine, fit the cost model, and report the simulator's error.
2. Replay the public Azure LLM inference traces.
3. Prefix caching, routers that see live queue depth, and a shortest-first that cannot starve long requests.
