# Predictions for the holdout, written 2026-12-29 21:40

The model was frozen before the holdout ran. All times are in milliseconds.

| run | policy | TTFT mean | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | pause p99 |
|---|---|---|---|---|---|---|---|
| hold-medium | chunked | 461 | 246 | 2910 | 34 | 107 | 755 |
| hold-busy | chunked | 787 | 393 | 3919 | 59 | 158 | 640 |
| hold-longer | chunked | 2840 | 921 | 19911 | 57 | 327 | 1276 |
| hold-short | chunked | 178 | 105 | 1018 | 38 | 62 | 429 |
| hold-bursty | chunked | 1562 | 385 | 10966 | 35 | 259 | 1281 |
| hold-policy | chunked | 2050 | 949 | 10920 | 92 | 241 | 1018 |
| hold-policy | short-prompt-first | 1651 | 747 | 9337 | 94 | 263 | 1032 |
