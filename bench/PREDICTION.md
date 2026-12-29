# Prediction written before the full run (2026-12-29)

Timing model fitted on the short trial run only:
`{'base': 0.016646, 'prefill': 0.000308, 'decode': 0.001088, 'prefill_step': 0.007374}`

Simulated maximum load: 1.84 requests/s. Time to first token, simulated:

| load | policy | mean | p50 | p99 |
|---|---|---|---|---|
| 90% | chunked | 0.52 s | 0.39 s | 1.92 s |
| 90% | short-prompt-first | 0.49 s | 0.38 s | 1.90 s |
| 110% | chunked | 1.39 s | 0.81 s | 6.55 s |
| 110% | short-prompt-first | 1.21 s | 0.74 s | 6.08 s |
