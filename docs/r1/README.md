# M1b-R1 · fixed-budget results

Recompute from this checkout with `python docs/r1/check.py` (Python 3.12).
No model downloads, network, training or pickle loading. The first 60 lines of
[evidence.jsonl](evidence.jsonl) contain run ID, seed, dataset, method, best
eligible validation log loss and frozen-model holdout log loss. The next 80
contain run ID, trial number, original state and replayed validation loss.

## What changed on unseen examples?

Medians across seeds 101–110 on one fixed split per dataset. Lower is better.
Wins, ties and losses compare each method with Random on the same seed.

| Dataset | Method | Validation | Holdout | Holdout vs Random (W/T/L) |
|---|---|---:|---:|---:|
| spambase | random | 0.168332 | 0.260727 | — |
| spambase | tpe | 0.165885 | 0.276804 | 2/0/8 |
| spambase | tpe-median | 0.169778 | 0.305466 | 0/0/10 |
| magic | random | 0.311284 | 0.302560 | — |
| magic | tpe | 0.309065 | 0.304196 | 3/0/7 |
| magic | tpe-median | 0.308410 | 0.301696 | 7/0/3 |

Recovered improvement: 24-spambase-105-tpe-median, trial 617, 0.169724 vs 0.172407.

Spambase seed 105 shows why early stopping deserves an audit. Continuing the
pruned trial through 30 epochs beat that study's best validation result.
The replay never entered model selection or holdout evaluation. One of 60
sampled pruned trials beat its final incumbent. Sampling three pruned trials
and one complete control per study does not estimate a global error rate.
All 80 replays matched the original loss prefix.

## Boundaries and provenance

The original 0.2.0 campaign stopped eight seconds into the first search after
a background CPU spike. No results carried over. R1 used the same two frozen
datasets, single CPU core, below-normal priority, schedule and 180-second budget.
It recorded transient spikes and stopped for competing compute or sustained
CPU use (60 continuous seconds at ≥1 aggregate core or ≥0.5 for one process).
The six-sample admission mean had to stay below one core. The earlier rule
would have flagged 563 of 2,792 monitoring samples on this trace. CPU contention
can change how many trials fit. Treat these as exploratory measurements.

10,442 completed trials, 8,331 pruned, 51 cut off by the budget, zero failed or
interrupted trials in R1. Holdout scoring was performed once without refitting.
Fixed splits do not establish general superiority. No rerun is needed to verify
the arithmetic. Reproducing wall-clock training exactly is outside this check.

Source report SHA-256: `2c2601aa43cd5dfb6c17c92918ea0c95ca8bf6a9ad1c83331fad311415de636b`. The raw report and model files
stay local. With the original report, `python docs/r1/check.py --export PATH`
prints the projection after checking its digest. The bundled data support
independent arithmetic checks, not independent verification of the raw training.

## Resource policy reference

[r1_policy.py](r1_policy.py) is the measured background-load rule, provided for
inspection. R1 recorded the original assess() reasons, then passed those reasons
and adjacent samples to Background.assess_sample on one persistent instance per
monitor. The six-sample admission check also required cpu / duration below 1.
The original CLI does not activate this rule. Host-specific orchestration, local
clearances, raw process inventories and model files are excluded.
