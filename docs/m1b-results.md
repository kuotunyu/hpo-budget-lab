# M1b · original protocol and interrupted attempt

The first study stopped after about eight seconds when a background process
exceeded the original 0.2-core threshold. Zero of 60 searches completed.
No partial results were reused in the [separate R1 comparison](r1/README.md).

## Design

- Two fixed M1a datasets, three search methods and seeds 101–110. Each search
  receives 180 seconds including startup, preprocessing, validation, serialization
  and ledger writes. Cleanup is separate. A full trial trains for 30 epochs.
- Each dataset uses all six method orders. Each method occupies each position
  three or four times across the ten seeds. No budget extensions or replacements.
- Freeze selections and the audit sample before follow-up. Sample up to three
  pruned trials and one complete trial per pruning study. Replay up to 80 trials
  with 30 seconds each and an aggregate limit of 3,600 seconds. Verify the loss
  prefix before comparing full results. Score selected models once on the holdout
  without refitting, with a 900-second limit.
- The original Windows controller requires an exclusive lease and reviews
  process counters throughout execution. Competing compute or a busy process
  stops the attempt. Preserve the interrupted attempt and its evidence.

The package in src retains these original checks. R1 changed resource admission
and monitoring. Its measurements are exploratory and have a separate identity.
