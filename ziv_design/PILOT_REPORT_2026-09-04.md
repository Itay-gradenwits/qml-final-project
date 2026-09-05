# QNN circuit review and pilot report — 2026-09-04

## Executive result

The `ziv-design-qnn` circuit is mathematically coherent and its central design claims
survived independent tests. I did not change the circuit topology. I made one exact
readout optimization and hardened the data and sweep pipeline for repeatability,
cross-platform execution, crash recovery, and meaningful timing/memory reporting.

The completed pilot contains 12 runs: B = 1, 4, 16, 64; three seeds each; 10 timed
training epochs per run. All runs completed and all 10 correctness tests passed.

The main conclusion is computational: the configured 15-depth, 3-seed noisy QNN sweep
is projected to take about **136.7 CPU-hours (5.7 days)** on this host. Repeating it for
the mandatory clean control raises the QNN portion alone to about **11.4 days**. This
excludes the NN control and gradient probe, so the current plan does not fit one
overnight run.

## Scope and environment

- Repository branch: `ziv-design-qnn`
- Inspected commit: `0766cf6`
- Host: Windows 10, CPU execution
- Python 3.9.13
- PyTorch 2.8.0+cpu
- NumPy 2.0.2
- Generated data: 4,000 train / 12,000 test, PCA 40 -> 10 dimensions, 82.8% variance
  retained
- Input clipping: 0.14% of train values and 0.13% of test values
- Actual changed labels: 13.2%; this is consistent with 27% random relabeling in a
  binary problem, where half of replacements are expected to equal the original label

The exact runtime, configuration, data SHA-256, and relevant-code SHA-256 are stored in
`results/sweep_qnn_noisy_pilot.meta.json`.

## Circuit assessment

The circuit uses 10 qubits and B data-reuploading blocks. Each block applies
RY(data), trainable RZ and RY rotations per qubit, and a CZ ring. The final CZ ring is
correctly omitted because it commutes with every local Z observable and therefore
cannot affect the mean-Z readout. Parameter count is 20B + 1 including the trainable
readout scale beta.

The local mean-Z readout is a good reliability choice. It removes the structural dead
parameters created by the older single-qubit readout. Tests found no exactly dead
parameter at B = 1, 2, or 4. The old Z0 light-cone pattern was independently reproduced
as 18, 14, 10, 6, 2 dead parameters in the last five blocks, confirming the rationale
for the redesign.

The trainable beta is also justified: it removes the cross-entropy floor caused by
bounded expectation values. In the short pilot beta remained finite (0.68–1.96), with
no sign of runaway confidence scaling.

No topology change was made because the existing tests support the current ordering,
entanglement pattern, liveness argument, and dense-matrix equivalence. Changing the
ansatz during a timing/reliability review would add scientific confounding without
evidence of a circuit error.

## Modifications made

1. **Exact direct mean-Z readout (`qnn.py`).** The model now projects probabilities
   directly onto a precomputed mean-Z sign vector instead of computing all 10 local
   observables and averaging afterward. A representative batch-2,000 microbenchmark
   reduced the readout operation from 0.31 ms to 0.04 ms. A new regression test proves
   equality with the explicit mean of all local observables to 1e-12.

2. **Cross-platform, per-run memory measurement (`sweep.py`).** Replaced the Unix-only
   `resource` import, which prevented the pilot from starting on Windows, with sampled
   resident memory via `psutil`. The old metric was also cumulative across the process;
   the new metric measures each run separately.

3. **Adaptive checkpointing (`config.json`, `sweep.py`).** B = 1 and B = 4 now run
   without checkpoint recomputation; B >= 8 retains checkpointing. The same B=1 seed-0
   full run fell from 290s to 225s (22% faster) with identical metrics. Additional
   warm runs completed in 185–186s. B=16 and B=64 retain the safer memory behavior.

4. **A real pilot budget (`config.json`, `sweep.py`).** Pilot mode now runs 10
   representative epochs, times training separately, and reports a projected
   500-epoch wall time. Normal noisy/clean sweeps remain at 500 epochs. The B=1
   projection (185–188s) closely matched the preserved full runs (185–225s), supporting
   the estimator while avoiding a roughly 20-hour preflight.

5. **Crash-safe resumability (`sweep.py`).** Completed `(size, seed)` rows are skipped
   on restart. Every row is flushed and synchronized to disk. A sidecar fingerprints
   config, data, runtime, and relevant source files and refuses to combine incompatible
   results. A post-run resume check skipped all 12 rows successfully.

6. **Independent shuffle RNG (`sweep.py`).** Each run now gives the DataLoader an
   explicitly seeded generator, so batch order cannot change if model initialization
   or diagnostics consume a different number of random values later.

7. **Safer data handling (`data.py`, `generate_data.py`).** CSV inputs are checked for
   non-finite features, non-integer labels, and out-of-range classes. The noisy-label
   cache is keyed by a hash of the clean labels and written atomically. Fresh-clone data
   generation now creates the missing `data/` directory.

8. **Cleaner diagnostics and dependencies.** Gradient loss conversion explicitly
   detaches the tensor, eliminating a PyTorch warning. `psutil` is documented in
   `ziv_design/requirements.txt`.

An alternative hand-written RY amplitude kernel was also evaluated and rejected: on
the actual batch shape it took 11.1 ms versus 7.4 ms for the existing einsum data layer,
and 14.0 ms versus 8.3 ms for the trainable layer. That experiment was reverted, so the
slower implementation is not present in the final changes.

## Correctness and reliability validation

The final `test_qnn.py` suite passed 10/10 checks:

1. state norm preservation;
2. one-qubit analytic closed form;
3. fast simulator versus independent dense-matrix simulation;
4. B=1 additive structure;
5. optimized direct mean-Z versus explicit local-observable mean;
6. no dead parameters for the local-sum readout;
7. old Z0 light-cone dead-parameter table;
8. checkpointed versus uncheckpointed output and gradient equality;
9. exact parameter count 20B + 1;
10. memorization of 24 random-label points.

Syntax checks passed for the modified Python files. A repeated one-epoch run produced
identical metrics, confirming deterministic initialization and shuffling. The completed
pilot was rerun in resume mode and all 12 rows were recognized and skipped.

## Pilot results

Values below are mean ± sample standard deviation across three seeds. These are
**10-epoch diagnostic metrics**, not converged model-quality claims.

| B | Params | Train err % | Test err % | Loss | Final grad norm | Beta | Pilot wall | Projected 500 epochs | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21 | 40.78 ± 2.37 | 38.20 ± 3.53 | 0.6650 ± 0.0080 | 0.0201 ± 0.0018 | 0.879 ± 0.217 | 5.5 ± 0.5 s | 186.5 ± 1.8 s | 347 MB max |
| 4 | 81 | 33.39 ± 3.12 | 28.88 ± 3.74 | 0.6329 ± 0.0158 | 0.0319 ± 0.0047 | 1.696 ± 0.163 | 20.7 ± 0.1 s | 753.8 ± 4.4 s | 451 MB max |
| 16 | 321 | 36.79 ± 2.32 | 42.16 ± 1.37 | 0.6740 ± 0.0083 | 0.0162 ± 0.0038 | 1.900 ± 0.056 | 105.5 ± 0.7 s | 4,153 ± 30 s | 455 MB max |
| 64 | 1,281 | 20.22 ± 0.78 | 49.76 ± 0.54 | 0.6782 ± 0.0002 | 0.0203 ± 0.0005 | 1.887 ± 0.007 | 409.1 ± 11.7 s | 16,216 ± 587 s  | 606 MB max |

No pilot point interpolated after 10 epochs, which is expected and should not be used
as evidence against eventual interpolation. Gradients remained nonzero at every depth,
so the pilot shows no immediate optimizer-death signal. The B=64 train/test separation
after only 10 epochs is not a double-descent result; it is an early-training diagnostic.

## Runtime feasibility

The measured projected cost per block is about 187.5 seconds in the uncheckpointed
shallow regime and 256.5 seconds in the checkpointed deep regime, per seed for 500
epochs. Applying those rates to the configured grid gives:

- shallow block sum (B < 8): 16;
- checkpointed block sum (B >= 8): 628;
- one full 15-depth sweep, one seed: about 45.6 hours;
- one full 15-depth sweep, three seeds: about 136.7 hours / 5.7 days;
- noisy plus clean QNN sweeps: about 273.4 hours / 11.4 days.

This projection assumes roughly linear scaling in B, which the B=16 and B=64 pilot
supports. It is a planning estimate, not a deadline guarantee. Memory is currently
controlled (606 MB observed maximum); compute time, not memory, is the binding risk.

## Recommendation

Do not launch the current full noisy+clean QNN grid expecting an overnight result.
Keep the completed pilot and correctness evidence, then choose a compute-aware design
before the scientific sweep. The least confounded options are:

1. obtain a substantially faster execution backend or more CPU throughput while
   keeping all capacities, epochs, and seeds;
2. pre-register a smaller adaptive capacity grid based on a tuning split, concentrating
   points around the observed interpolation threshold;
3. use staged successive halving on training budget, but explicitly treat that as a
   changed experimental protocol because it may remove slow-converging deep models.

Reducing seeds below three is not recommended: the pilot already shows meaningful
seed spread at B=1 and B=4. Reading the 10-epoch errors as final performance is also not
recommended. The next scientific step should be optimizer/convergence tuning on a
training-only validation split, followed by a revised, pre-registered compute budget.

## Artifacts

- Final pilot: `results/sweep_qnn_noisy_pilot.csv`
- Reproducibility metadata: `results/sweep_qnn_noisy_pilot.meta.json`
- Per-run traces: `results/traces/qnn_noisy_pilot_*.csv`
- Original checkpoint-all timing baseline: `results/baseline_checkpoint_all/`
- Preserved full-epoch B=1 validation runs: `results/baseline_full_epoch_shallow/`
