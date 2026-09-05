# ziv_design — QNN double descent

Ziv's working copy. Design rationale: [QNN_DESIGN.md](QNN_DESIGN.md). NN baseline and
trial history: [../EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md). Nothing here imports from
`../src` — the root is shared with a partner, so this folder is self-contained and
pinned.

**Status: `test_qnn.py` passes (10/10). The 2026-09-04 pilot is complete; see
[PILOT_REPORT_2026-09-04.md](PILOT_REPORT_2026-09-04.md).**

Verified environment: project-root `.venv`, Python 3.9.6, torch 2.8.0, numpy 2.0.2,
matplotlib 3.9.4. These are *not* the versions pinned in `../requirements.txt`
(`numpy==2.5.2` needs Python >= 3.11); record the actual versions in the report.

`python` only exists inside an activated venv. Either activate it, or call the
interpreter directly, which cannot fail from a forgotten activation:

```
../.venv/bin/python test_qnn.py
```

## What the model is

10 qubits, one per PCA component. Capacity knob is `B`, the number of data re-uploading
blocks. One block: `RY(x_j)` encode, then `RZ(theta)` and `RY(theta)` per qubit, then a
CZ ring. Readout is `m = mean_j <Z_j>` over all ten qubits, times a trainable scale
`beta`, into `[m, -m]` and `CrossEntropyLoss`. **20B + 1 parameters, all live at every
depth** — that is the point of the local-sum readout, see finding 1 in the design doc.

The CZ ring is omitted in the final block only: it is diagonal, every `Z_j` is diagonal,
so it is exactly the identity as far as the readout is concerned.

## Setup

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Regenerate the data (gitignored, so it is not in a fresh clone):

```
cd ../src && python generate_data.py && python reduce_dim.py && cd ../ziv_design
```

Expect `40 -> 10 dims, 82.8% of variance kept`.

## Run order

```
../.venv/bin/python test_qnn.py                 # 1. correctness. passes 8/8
../.venv/bin/python sweep.py --model qnn --noisy --pilot      # 2. timing, memory, 4 points
../.venv/bin/python sweep.py --probe                          # 3. barren-plateau landscape probe
../.venv/bin/python sweep.py --model qnn --noisy               # 4. the real sweep
../.venv/bin/python sweep.py --model qnn --clean                # 5. the control. not optional
../.venv/bin/python sweep.py --model nn  --noisy                 # 6. matched classical control
../.venv/bin/python plot.py --model qnn                           # 7. verdict + figure
```

Step 2 exists to answer whether steps 4–6 fit the budget **before** you start them. Read
`peak_mem_mb` and `estimated_full_wall_s` in
`results/sweep_qnn_noisy_pilot.csv`. Pilot mode runs `pilot_n_epoch: 10` representative
epochs and separately times training, then projects that portion to the configured
500-epoch budget. Normal sweeps still run all 500 epochs. Cost is roughly linear in
`B`, and a geometric sweep is dominated by its largest few points.

## Files

| | |
|---|---|
| `config.json` | every knob. Change nothing else to change the experiment |
| `data.py` | PCA CSV loading, cached label noise, angle rescaling |
| `qnn.py` | torch statevector simulator, the QNN module, the NN control |
| `gradients.py` | landscape probe (plateaus) and training gradient trace |
| `sweep.py` | runs a sweep or a probe, writes CSVs |
| `plot.py` | three-panel figure and the printed verdict |
| `test_qnn.py` | correctness suite, including a dense-matrix cross-check |

## Why the simulator is hand-rolled, not PennyLane

At 10 qubits the statevector is 1024 amplitudes, so per-gate Python dispatch dominates
the arithmetic. The `RZ` layer and the `CZ` ring are both diagonal in the computational
basis, so each applies as a single elementwise multiply across the whole register — 22
tensor ops per block instead of 40. `test_qnn.py` validates it against an independent
dense-matrix implementation, which is the point of writing that test.

## Memory

Backprop through `B` blocks would store ~22 intermediate `(batch, 1024)` complex tensors
per block: at `B=200`, `batch=500` that is roughly 9 GB. `checkpoint_blocks: true`
stores only block boundaries and recomputes inside a block during backward, cutting it
to ~0.8 GB for ~1.3-2x extra forward compute. The pilot uses
`checkpoint_min_blocks: 8`, so B=1 and B=4 avoid needless recomputation while deeper
runs retain the memory protection. Re-run `test_qnn.py` if this threshold or the
checkpoint implementation changes.

CPU only. MPS support for complex tensors is unreliable; do not set a device without
re-running `test_qnn.py`.

## Reliability practices baked in

- **3 seeds per sweep point.** `seeds: [0, 1, 2]`. The classical baseline measured seed
  noise at ~1.5 points against a ~4 point effect; one seed per point cannot separate
  them. `plot.py` refuses to treat sigma as an error bar below 3 seeds.
- **Corrupted labels are generated once and cached to disk.** The QNN and the NN control
  must see byte-identical labels; regenerating them would drift if any RNG call order
  changed.
- **Pre-registered interpolation criterion**, fixed before any results: the threshold is
  the smallest capacity with train error exactly 0.00. Recorded per row as
  `interpolates`.
- **Convergence is recorded, not assumed.** `train_loss`, `final_grad_norm`, and a
  per-epoch trace in `results/traces/`. With the trainable `beta` the old
  `ln(1 + e^-2) = 0.127` loss floor is gone, so the loss column means something again.
- **Gradient probe runs in float64.** float32 cannot resolve 1e-8, which is the regime
  being measured.
- **The probe asserts no parameter has roundoff-level gradient variance.** Threshold is
  relative (`DEAD_REL = 1e-12` of the median), because a structurally dead parameter
  lands at ~1e-32 in variance rather than bit-exact zero — measured, see below. An
  earlier version tested `== 0.0` and would never have fired.
- **`test_z0_readout_reproduces_the_lightcone_table`** is a regression test on the
  analysis, not the code. Under the old single-qubit readout it checks the dead count
  per block against the predicted 18, 14, 10, 6, 2 counting back from the end,
  saturating at 50 for B >= 6. Confirmed exactly at B = 1, 2, 3, 4, 6, 8. Live
  gradients measure ~1e-1 and dead ones ~1e-16, fourteen orders apart.
- **`test_can_overfit_tiny`** memorizes 24 random-label points. Without it, a flat sweep
  is ambiguous between "no capacity" and "the optimizer is broken".
- **Wall clock and peak memory per point**, because the compute budget is a named risk.
- **Every CSV is flushed per row**, so a crash keeps everything already computed.
- **Interrupted sweeps resume safely.** Completed `(size, seed)` rows are skipped, and
  a metadata sidecar fingerprints the config, dataset, runtime, and relevant source
  files so incompatible results cannot be silently mixed.
- **Batch order has its own explicit seed.** It no longer depends on how many random
  numbers model construction or future diagnostics happen to consume.
- **Peak memory is sampled per run on every supported OS**, rather than using the
  Unix-only cumulative process high-water mark (which failed on Windows and made later
  sweep points inherit earlier peaks).
- **The label-noise cache is keyed by the clean labels and written atomically**, so a
  regenerated same-length dataset cannot silently reuse stale corruptions.

## Still to do

- Generate the data, then run the pilot. Nothing below `test_qnn.py` has been executed.
- Tune the QNN optimizer on a split held out **from train**, never on the 12000-point
  test set. `qnn_lr` and `batch_size` are guesses.
- `n_epoch: 500` and `batch_size: 500` give 4000 optimizer steps. Check the traces: if
  loss is still falling at epoch 499, raise `n_epoch` rather than reading the sweep.
- Decide whether `clip_sigma: 3.0` is right. It clips ~0.3% of a Gaussian tail per
  component; the actual clipped fraction is printed at load.
