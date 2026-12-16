# M1a engineering protocol

Approved scope: tools, tests and at most ten minutes of CPU calibration. Formal studies and
holdout scoring are deferred until the calibration report is discussed.

## Fixed data and model

Source files must match the known row/feature schemas. Feature-identical rows, including
conflicting labels, share a group. Five StratifiedGroupKFold partitions (seed 20261103) assign
folds 0/1/2 to training, 3 to validation, 4 to holdout. Approximate proportions and class counts
are recorded; group integrity takes precedence over exact 60/20/20 sizes. Original order is
preserved within partitions. Test labels are inspected only for split stratification/quality,
never for model selection or scoring during M1a.

The estimator is sklearn MLPClassifier, single hidden layer, Adam/ReLU, batch size up to 128,
no internal early stopping, up to 30 calls to partial_fit. Imputation and scaling fit training
only. Learning rate 1e-4..1e-2 and alpha 1e-6..1e-1 are log-uniform; widths are 32/64/128.
The model seed hashes the replicate seed and canonical parameters.

The objective is the **last full epoch** validation log loss, never the best intermediate value.
Finite accuracy and balanced accuracy are diagnostic; for MAGIC they are not a domain-optimal
decision objective. A divergence fails the trial and stops the current worker, preserving evidence.

## Search and time

Random+Nop, TPE+Nop (startup10) and TPE+Median (startup5 completed, warmup5, min3 comparable)
use one worker and one native math thread. Steps are zero-based: 0..4 cannot prune;
step5 is the first eligible median comparison. A full final epoch is finalized, not retrospectively pruned.

Standalone `run` starts a monotonic deadline before process launch. Startup/imports, study
initialization, proposal, model training, validation, logging and checkpointing occur inside it.
Only a COMPLETE objective both observed and terminal-recorded before the deadline is eligible.
The supervisor terminates its Popen child on expiry, waits at most three seconds, then kills that
same child if necessary. No global process-name kills or operations on another session's stack.
Cleanup is separately timed. Partial event tails remain raw and are disclosed in derived output.

States are COMPLETE, PRUNED, FAILED, BUDGET_EXHAUSTED, INTERRUPTED and UNKNOWN. Optuna FAIL
alone cannot distinguish the latter failure causes; raw terminal events and supervisor receipts do.
An unfinished database trial remains untouched; reporting accounts for it without rewriting history.

## Calibration is feasibility, not the formal comparison

Exactly one real-data campaign is intended. A parent supervises **one model interpreter**
(with the standard virtual-environment launcher on Windows), with a 550-second aggregate hard
deadline, leaving 50 seconds of headroom under the user's 600-second cap. The model interpreter
creates no model subprocesses. CPython 3.12's Windows launcher puts its interpreter in a
kill-on-close Job Object; a Windows integration fixture verifies actual interpreter termination
on supervisor timeout. This does not guarantee termination of arbitrary descendant trees.
All six studies run sequentially inside the model interpreter. Each study
targets up to 80 seconds / 12 trials / 30 epochs; its cooperative deadline is checked at epoch
boundaries. The aggregate limit remains externally enforced even if a fit call hangs.

This deliberately amortizes imports after the first study. Per-entry cleanup/initialization is
not equivalent to six standalone cold starts, and an in-flight epoch may cross an entry's target.
Late results are still ineligible. These timings support feasibility only, **not arm ranking or
an equal-budget effectiveness claim**. M1b must use standalone supervised studies and rotate order.

Order: Spambase Random/TPE/TPE+Median, then MAGIC TPE+Median/Random/TPE; seed17. No holdout
evaluation, follow-up tuning, counterfactual audit, automatic retry or formal experiment follows.
Missing entries and arms unable to pass TPE startup are reported rather than extending the cap.
Rendering and raw verification happen after all model work stops and are separately disclosed.

## Persistence and recovery

The state checkpoint contains sampler/pruner state plus a digest of all trial parameters,
distributions, intermediate values, terminal states and user attributes. SQLite is single-writer;
a local exclusive lock prevents overlapping sessions. Checkpoint is written only at a clean trial
boundary. A crash between database and checkpoint updates causes a refusal, not a rollback.
Identity binds code/environment/data in runner use. Hashes do not authenticate untrusted pickle.

Resume is a Python StudySession API for trusted engineering work; there is no CLI shortcut to
resume interrupted calibration. Its 12-continuous vs 6+6 deterministic test crosses TPE's startup
boundary. It does not promise identical wall-time runs or cross-machine floating point results.

## M1b work intentionally not implemented/run

Thirty paired-seed studies, frozen final-model artifacts, one holdout evaluation per selected
model, and independent sampled pruning audit. Audit prefix tolerance remains atol1e-8/rtol1e-6;
its costs and incomplete samples must be separate from search. Before M1b, explicitly freeze the
formal time budget, add artifact/audit commands and review those changes. No claims about formal
results can be drawn from current software checks.

## References

- [Optuna state persistence](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/001_rdb.html)
- [Optuna reproducibility and SQLite constraints](https://optuna.readthedocs.io/en/stable/faq.html)
- [MedianPruner](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html)
- [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)

- [CPython 3.12 Windows launcher run_child](https://github.com/python/cpython/blob/3.12/PC/launcher.c)

## M1b successor status (2026-11-03)

The original30-study draft above was superseded by explicit approval for60studies:180seconds,
seeds101–110 per dataset/method. Implementation is now in version0.2.0; the original M1a record
remains historical. See docs/superpowers/specs/2026-11-03-m1b.md for the approved scope and
[m1b-results.md](m1b-results.md) for verified tools and pending resource admission. No formal result
is implied by tool/test completion.
