# HPO Budget Lab

Does adaptive search or early stopping find better models under a fixed time budget?
This CPU-only research engineering project makes that question measurable while retaining
failed trials, deadline truncation and search overhead.

## What did three minutes buy?

Each method had 180 seconds on one CPU core per seed. Across ten paired seeds,
TPE beat Random on Spambase validation loss seven times, but only twice on the
untouched holdout. Adding median pruning lost all ten holdout comparisons with
Random on Spambase and won seven on MAGIC. The MAGIC median gain was small
(0.302560 to 0.301696 log loss, lower is better).

Keep a random baseline and test pruning separately on each task. The validation
winner can change when evaluated on unseen data. Keep the holdout for final
evaluation and use fresh splits to test any new decision.

[Inspect the paired results and a missed trial](docs/r1/README.md) or run
`python docs/r1/check.py` with Python 3.12. This needs only the standard library.

**Scope.** The original M1b run stopped during its first study. The separate
exploratory M1b-R1 run completed 60 searches, 80 replays and 60 frozen-model
evaluations under a revised CPU policy. The CLI below retains the original guard.

## What is implemented

- Official-data parsers, content hashes and grouped train/validation/test splits.
- An epoch-wise sklearn MLP, train-only preprocessing, deterministic configuration seeds.
- Random, TPE and TPE+MedianPruner; sequential SQLite studies with a single writer lock.
- Sampler/pruner snapshots checked against database state before trusted-local boundary resume.
- A supervisor that terminates only its owned worker on expiry; raw stdout/stderr and events remain.
- Derived JSON, Markdown and SVG reports that exclude late or partial objectives.
- A single bounded calibration process: two datasets, three arms, at most 12 trials each.

There is no service to deploy, GPU requirement, paid API or automatic experiment scheduler.

## Local setup (Windows, Python 3.12)

```powershell
uv sync --locked --python 3.12
uv run --locked hpo-budget --help
uv run --locked pytest -q tests
python -m unittest discover -s docs/r1
uv run --locked ruff check src tests
```

All data, raw studies, checkpoints and evidence belong in ignored `.local/`. Obtain the small
official archives from the sources below and keep their original bytes. Extract only
`spambase.data` / `magic04.data` to `.local/data/raw/`, preserving adjacent source documentation.

```powershell
uv run --locked hpo-budget prepare --dataset spambase --raw .local/data/raw/spambase.data --output .local/data/spambase
uv run --locked hpo-budget prepare --dataset magic --raw .local/data/raw/magic04.data --output .local/data/magic
```

Preparation refuses to overwrite an existing bundle. Its manifest records file hashes,
indices, class counts, missing values, duplicates and label conflicts. Training opens only
`training.npz`; `holdout.npz` is used only after selections are frozen.

After coordinating CPU availability, a bounded engineering study can be invoked explicitly:

```powershell
uv run --locked hpo-budget run --bundle .local/data/spambase --output .local/runs/engineering-001 --arm random --seconds 20 --max-trials 2 --epochs 2
uv run --locked hpo-budget report .local/runs/engineering-001
```

Run directories are exclusive. Never reuse one to hide a failed attempt. `run` is deliberately
limited to 80 seconds, 12 trials and 30 epochs in M1a. This is not a full formal sweep interface.

The `calibrate` command accepts `--spambase`, `--magic` and a fresh `--output` directory.
It must be explicitly scheduled; it is **not** part of setup, tests or default commands.
This milestone allows only one real-data campaign, with a 550-second hard model-work limit
and a 600-second total safety allowance. See [protocol](docs/protocol.md) for the timing distinction.

## Scope and interpretation

M1a tests recovery mechanics on cheap deterministic objectives; it never resumes an interrupted
wall-clock study as if it were continuous. Pickle snapshots are **trusted local artifacts only**:
their hashes detect accidental mismatches, not malicious replacements. Do not load downloaded
or other users' checkpoints. A stale writer lock requires investigation, never automatic deletion.

Runtime limits and negative results are outcomes to report, not reasons to quietly rerun.

## Data attribution

- Hopkins, M., Reeber, E., Forman, G., & Suermondt, J. (1999).
  [Spambase, UCI](https://archive.ics.uci.edu/dataset/94/spambase),
  DOI [10.24432/C53G6X](https://doi.org/10.24432/C53G6X), CC BY 4.0.
  Its source-specific features limit general spam-filter claims.
- Bock, R. (2004). [MAGIC Gamma Telescope, UCI](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope),
  DOI [10.24432/C52C8B](https://doi.org/10.24432/C52C8B), CC BY 4.0.
  Monte Carlo generated; class proportions and error costs do not represent a deployment population.

The original learning notebooks are preserved separately. This package is a new implementation;
it does not relabel old exercises as a completed research benchmark.

M1a is complete locally: [verification and calibration results](docs/m1a-results.md).
See the R1 evidence above for the follow-up comparison.

## M1b formal tools (0.2.0)

The approved successor is implemented and locally verified; see
[tool verification and resource status](docs/m1b-results.md). The original attempt was interrupted.

- 180 seconds × 2 datasets × 3 methods × 10 seeds, separate supervised processes.
- Exact M1a dataset hashes prevent swapped or unrelated bundle inputs.
- Deadline-eligible fitted artifacts, frozen audit samples and single-attempt holdout scoring.
- Conservative Windows resource admission plus ongoing monitoring; interruptions never auto-retry.

`hpo-budget formal-prepare --spambase PATH --magic PATH --output NEW_PATH` only freezes a campaign.
`hpo-budget formal-execute NEW_PATH --clearance CLEARANCE_JSON` requires fresh reviewed clearance;
never fabricate it just to launch. It binds campaign SHA256, created/expires Unix timestamps
(max255minutes), fixed CPU affinity, and the checked session IDs/clear flags/evidence descriptions.
Any conflicting session, stale input, existing attempt/lease, foreign compute process or missing
monitor evidence refuses execution. Review idle-service false positives instead of killing services.
The formal commands deliberately accept only this frozen experiment, not arbitrary datasets/budgets.

`hpo-budget formal-report NEW_PATH` derives reports and verifies frozen identities without training.
Raw/failed artifacts remain local and ignored by Git. Trusted-local pickle files are never safe to
load from an untrusted source merely because a hash matches. No GPU, service deployment or paid API.
