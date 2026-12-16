# M1a verification record

Date: 2026-11-03, Asia/Taipei. Historical engineering calibration.

## Software

- 50 tests passed in 12.71 seconds; Ruff passed. Tests cover grouped splitting, train-only
  preprocessing, real sklearn subprocess execution, deadline termination, ledger corruption,
  failed/pruned/late result exclusion, trusted boundary resume beyond TPE startup, calibration
  sequence expiration and retention of unattempted entries. The final suite uses the installed
  0.1.1 wheel and verifies that timeout also stops the actual interpreter behind the Windows
  virtual-environment launcher; this is not a claim about arbitrary descendant processes.
- Wheel and sdist built successfully; wheel contains 15 files and no `.local` evidence.
- Runtime lock: Python 3.12.13, Optuna 5.0.0, scikit-learn 1.9.1, NumPy 2.5.4,
  SciPy 1.18.1, SQLAlchemy 2.1.6, Matplotlib 3.11.2, threadpoolctl 3.7.0.
- Independent read-only review found three P2 issues; RED tests reproduced them, fixes passed.
  The reviewer rechecked ledger integrity, corrupt-record refusal and interrupted-startup timing.
  A further negative-timing guard was added and verified. Review did not execute tests itself.

## Data preflight

| Task | Rows × features | Missing cells | Duplicate feature rows | Conflicting-label groups | Train / validation / holdout |
|---|---:|---:|---:|---:|---|
| Spambase | 4,601 × 57 | 0 | 394 | 3 | 2,761 / 919 / 921 |
| MAGIC | 19,020 × 10 | 0 | 115 | 0 | 11,412 / 3,804 / 3,804 |

No duplicated-feature group crosses partitions. Conflicts are retained, not deleted. Holdout
labels are used for splitting only; no model has been evaluated against holdout.

Raw SHA256:

- Spambase: `b1ef93de71f97714d3d7d4f58fc9f718da7bbc8ac8a150eff2778616a8097b12`
- MAGIC: `e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a`

Attribution and limits are in the README; exact archives, manifests, class counts and all hashes
are retained in `.local/data/`.

## Clean wheel environment finding

Three 20-second packaging-smoke attempts using the D-drive wheel environment reached no trial
before their deadline.

The same wheel and locked runtime dependencies, installed in a separate C-drive environment,
completed the same one-trial/two-epoch packaging smoke within its unchanged 20-second budget:
worker elapsed 3.641 seconds; native thread counts [1,1,1], source unchanged, no holdout access.
This isolates an environment/storage-path sensitivity; the precise OS/storage cause is unconfirmed.
There was no source patch, silent timeout extension or replacement of failed evidence.
The first D-drive import and Matplotlib cache initialization also incurred overhead outside model work.

## Completed bounded calibration

One campaign ran on 2026-11-03 at 03:50 Asia/Taipei, exiting normally after **117.547 seconds**
including worker startup, below the 550-second hard deadline and 600-second user cap. Supervisor
cleanup was 0.0 seconds. Postprocessing/audit took another 0.937 seconds; no model was rerun.

| Dataset / arm | COMPLETE | PRUNED | Entry wall seconds |
|---|---:|---:|---:|
| Spambase / Random | 12 | 0 | 16.109 |
| Spambase / TPE | 12 | 0 | 14.485 |
| Spambase / TPE + Median | 7 | 5 | 9.562 |
| MAGIC / TPE + Median | 9 | 3 | 25.719 |
| MAGIC / Random | 12 | 0 | 25.188 |
| MAGIC / TPE | 12 | 0 | 22.891 |

All 72 started trials have terminal records: 64 COMPLETE and 8 PRUNED; zero FAILED,
BUDGET_EXHAUSTED, INTERRUPTED or UNKNOWN. All completed trials contain 30 epochs and use the
last epoch's loss. Pruned trials retain their intermediate records. SQLite and event counts
match, with no late complete result, incomplete event tail or remaining writer lock.
Both unpruned TPE entries passed startup10, but two adaptive proposals are insufficient to
compare search quality. This is an engineering feasibility result only.

The measured runtime is **0.1.0, commit `38fd039`**, source digest
`6af63925fbda49e3143fa20907517794fcc53206f500a567be5cedf75659f177`.
Source identity remained unchanged throughout. Afterward, a relative report-output path raised
an exception; its failed log is retained. An absolute-path audit succeeded without retraining.
Version 0.1.1 fixes path resolution in reporting and adds a regression assertion; it does not
reattribute the calibration to the new code. The original 0.1.0 runtime and raw evidence remain.

### Resources and interpretation limits

Calibration used a shared Windows host with one native math thread, below-normal
priority and affinity set to logical CPU 23. Other workloads were active.
Calibration times describe that environment only. Raw records remain private.
