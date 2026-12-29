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
| `short-prompt-first` | `chunked`, admitting short prompts first. Each prompt token counts like 1 ms of arriving later, so long prompts still get their turn. It uses only what a server knows on arrival |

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

## How close is it to a real server?

Measured against vLLM 0.36.0 serving Qwen2.5-1.5B-Instruct on one NVIDIA T4 (a free Kaggle GPU).

The first timing model, the three terms above plus a fixed cost for any step that reads a prompt,
explained 73% of the variation in step times. Two more terms raised that to 99.7%:

| Term | Fitted value | What it is |
|---|---|---|
| base | 16.98 ms | every step |
| any prompt read | 15.1 ms | added once when the step reads a prompt |
| prompt token read | 82 us | |
| generating request | 115 us | |
| context token | 0.85 us | each token a generating request looks back over |
| read depth | 0.31 us | per prompt token read, per token already read before it |

The last term matters most for long prompts: the end of a long prompt costs far more to read than
its start, because each new token looks back over every token before it.

### On traffic the model had never seen

The two extra terms were chosen after looking at the first test runs, so those runs cannot judge
them. The model was then frozen, its predictions written down
([bench/PREDICTION_HOLDOUT.md](bench/PREDICTION_HOLDOUT.md)), and only then was new traffic sent to
the server. Average error over five new runs (2,305 requests), including loads and prompt lengths
not used for fitting:

| | All six terms | Without the last two | Placeholder values |
|---|---|---|---|
| Time to first token, median | 10% | 36% | 84% |
| Time to first token, 99th percentile | 6% | 58% | 93% |
| Time per later token, median | 8% | 38% | 80% |
| Time per later token, 99th percentile | 7% | 62% | 91% |
| Longest pause, 99th percentile | 3% | 77% | 95% |

No single one of the 25 numbers was off by more than 14%. Sending the same traffic twice moved the
real numbers by under 1%, except time per token at the 99th percentile, which moved 12%.

It is weaker at the edge of what the server can carry. At 100% of maximum load it got the gain from
`short-prompt-first` about right but put the median and mean waits themselves 22% to 26% too low (99th
percentile: 5% to 7%), because small errors in step time pile up in the queue.

### Does `short-prompt-first` help on the real server?

Yes, for the wait for the first token. It ran on vLLM's priority scheduling, with each request's
priority set to its arrival time in milliseconds plus its prompt length.

| Load (share of maximum) | Mean wait, vLLM default | Mean wait, short-prompt-first | Change |
|---|---|---|---|
| 90% | 621 ms | 537 ms | 14% shorter |
| 100% | 2,638 ms | 2,183 ms | 17% shorter |
| 110% | 2,840 ms | 2,221 ms | 22% shorter |

(Each row is one run on its own traffic, so compare across a row, not down a column.) The price:
time per later token at the 99th percentile was 3% to 15% worse. Serving short jobs first is an old
idea; the point here is that at 100% load the simulator predicted the size of the gain before the
server was asked (20% predicted, 17% real).

### What this does not show

One GPU, one model, a 512-token step budget, no prefix caching, synchronous scheduling, and vLLM's
Transformers model backend. The values above, the last term above all, may differ on other setups.

### Repeating it

`bench/` holds the harness. `build_kernel.py` packs it into a private Kaggle kernel, `fit.py` fits
the timing model to a run's step log, and `compare.py` replays the same requests in the simulator.

```
python bench/compare.py bench/results_holdout    # the holdout table, from the saved measurements
```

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

**Read these as comparisons, not predictions.** The tables in this section use the placeholder
step-time model (8 ms, plus 0.06 ms per prompt token read, plus 0.15 ms per generating request), not
the measured one above. Pass `--step-base`, `--per-prefill-token`, `--per-decode`,
`--per-prefill-step`, `--per-context-token` and `--per-depth` (all in seconds) to use your own.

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

1. Rerun the tables above with the measured timing model.
2. Measure a second setup (vLLM's native model backend, another GPU) to see which terms carry over.
3. Replay the public Azure LLM inference traces.
4. Prefix caching, routers that see live queue depth, and a shortest-first that cannot starve long requests.
