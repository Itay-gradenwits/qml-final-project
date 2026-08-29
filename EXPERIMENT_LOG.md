# Experiment log — double descent on MNIST-1D

**Goal:** reproduce deep double descent on a classical NN, then repeat it with a QNN.

**The constraint driving every decision below:** we need a setting that shows a *clear*
double descent curve **and** is small enough that a QNN can actually reach the
interpolation threshold in simulation. Those two pull in opposite directions.

Reference: `mnist1d/notebooks/deep-double-descent.ipynb` (Greydanus). Our code:
`src/generate_data.py`, `src/double_descent.py`, `src/plot_results.py`.

---

## Setup notes

- **Training rules are his, unchanged:** SGD `lr=0.01`, `momentum=0.9`, batch 100,
  500 epochs fixed. "Convergence" in his code is just that fixed budget — there is no
  early-stopping criterion.
- **Label noise is his cell 4:** replace a fraction of *training* labels with a uniform
  random class. With K classes only (K-1)/K of those actually flip.
- **We do not call `make_dataset` for normalization.** It standardizes over the whole
  dataset and *then* splits (`mnist1d/data.py:87-93`), fitting the scaler on data it
  later evaluates on. Verified: train+test concatenated has std exactly 1.0000000000
  while train alone is 0.9976 and test alone is 1.0094.
- Each sweep point is **one seed**. See the jitter measurement below.

---

## Trial 1 — 20 features, N=4000 / 12000 test, 10 classes

The baseline reproduction. Sweep `h = 2..300`.

| | first min | peak | end | rise |
|---|---|---|---|---|
| noisy | 49.79 @ h=16 | **56.34 @ h=61** | 48.87 | **+6.55** |
| clean | — | none (monotone) | 40.98 @ h=230 | — |

**Textbook result.** Train error hits exactly 0.00 at h=61 (5683 params vs 4000
examples) — the peak sits precisely at the interpolation threshold. The clean control
is flat through the threshold, so **label noise is what causes the peak**.

**Problem:** threshold at ~5700 parameters. A 20-qubit QNN would need ~140 layers to
reach that. Not simulable.

→ *Decision: shrink N to pull the threshold down. Double descent depends on the
params/N ratio, so both can slide together.*

---

## Trial 2 — 10 features, N=500 / 1500 test, 10 classes

Shrank the training set **and** the input size at once (input size was cut to make the
QNN cheaper — each 5 qubits dropped is ~32× less simulation).

| | best test error | shape |
|---|---|---|
| noisy | 76.13 | flat, spread 2.6 ≈ noise |
| clean | 71.87 | flat |

**Failed.** 71.9% error clean = **28% accuracy** on 10 classes. Compare 59% at 20
features. The task is nearly unlearnable — there is no generalization to lose and
recover, so no U-shape. Interpolation mechanics still worked (train error → 0 at h=61),
so this is a signal problem, not a bug.

**Cause was ambiguous:** both features and N changed. Needed to isolate.

---

## Trial 3 — 20 features, N=500 / 7500 test, 10 classes

Back to 20 features, keeping the small training set. Test set kept large (7500) on
purpose: test evaluation is one forward pass, so a big test set is nearly free and
cuts the standard error to ~0.5 points.

| | first min | peak | end | rise |
|---|---|---|---|---|
| noisy | 67.88 @ h=7 | 71.39 @ h=27 | 65.75 | +3.51 (6.7 SE) |
| clean | 63.43 @ h=9 | 66.09 @ h=21 | 60.11 | +2.66 (4.9 SE) |

**Isolation confirmed: 10 features was the problem, not N=500.** The peak is back and
both curves recover below their first minimum.

**But the control got weaker.** At N=4000 the clean curve was flat; here it peaks too,
at ~75% the size of the noisy one. With only 500 examples the model overfits the
*sampling* noise of a tiny training set — corrupted labels add to that rather than
being the sole cause. Threshold now at 1603 params, which a QNN could plausibly reach.

---

## Trial 4 — 15 features, N=500 / 7500 test, 10 classes

Testing whether 15 qubits (32× cheaper than 20) keeps enough signal.

| | first min | peak | end | recovers? |
|---|---|---|---|---|
| noisy | 67.71 @ h=12 | 71.71 @ h=16 | 69.07 | **no** |
| clean | 65.08 @ h=5 | 68.84 @ h=21 | 64.63 | barely |

**Marginal.** The peak survives and is statistically significant, but the noisy curve
never recovers — it just sits at ~69–70 forever. The second descent is the headline
claim, and 15 features loses it. Clean ceiling drops 60.1 → 64.6 vs 20 features.

---

## Jitter measurement

Same hidden size, 5 different seeds, 15 features / N=500 / noisy:

```
h=16:  70.53  69.92  70.69  70.31  71.39     spread 1.47   std 0.48
h=61:  70.03  70.45  71.52  69.89  69.95     spread 1.63   std 0.61
```

**Seed noise is ~1.5 points. The double descent effect is ~4 points.** So roughly a
third of the signal size is pure randomness — this is the wobble between adjacent
points in the plots. Averaging 5 seeds would cut it to ~0.7.

---

## Diagnosis: why the plots look bad

500 examples ÷ 10 classes = **50 per class**. Peak accuracy is ~35%, so the entire
curve is compressed into a narrow, bad band. A 3-point effect inside a 60–70% error
range is invisible by eye.

The best result was Trial 1. Everything since has been degradation in service of QNN
feasibility.

---

## QNN feasibility arithmetic

Target: sweep 40 → 2000 params, threshold ≈ N. Angle encoding, data re-uploading
blocks, 2 rotations per qubit per block.

| qubits | amplitudes | params/block | blocks for 1600 params | depth | verdict |
|---|---|---|---|---|---|
| 20 | 1,048,576 | 40 | 40 | ~200 | infeasible |
| 15 | 32,768 | 30 | 53 | ~265 | borderline |
| 10 | 1,024 | 20 | 80 | ~400 | cheap, but task dead at 10 features |

Each 5 qubits dropped is ~32× less work per gate.

---

## Trial 5 — binary classification (current)

**Rationale:** with 2 classes we get 250 examples per class instead of 50, and the
accuracy range opens from ~25 points to ~40. Also gives the QNN a single-qubit ⟨Z⟩
readout — a *local* observable, which is the main defence against barren plateaus.

Made `classes` a config key so any digit subset works (`build_template` slices
`get_templates()` and relabels to 0..K-1).

**0 vs 1 turned out far too easy** — 4.4% test error with h=4. Screened 10 pairs at
h=30, 60 epochs, 15 features, N=500:

| pair | accuracy | | pair | accuracy |
|---|---|---|---|---|
| (4,9) | 51% — chance | | (7,9) | 82% |
| (2,5) | 59% — too hard | | (2,8) | 84% |
| **(6,8)** | **74%** | | (3,8) | 93% — too easy |
| **(0,3)** | **77%** | | (5,6) | 94% — too easy |
| (1,7) | 78% | | (0,1) | 95% — too easy |

**Chose (0,3).** ~77% leaves ~27 points of headroom above the 50% chance line for a
dip to show, versus 5 points for 0-vs-1.

Also required: output layer 10 → 2, noise `randint(0,10)` → `(0,2)`, and
`LABEL_NOISE` 0.15 → **0.27** to keep the real flip rate at ~13.5% (with 2 classes a
random relabel lands on the original half the time).

`CrossEntropyLoss` unchanged — it handles K=2 correctly with 2 output units, and
keeps the code generic for K>2.

**Result at 15 features / N=500: failed.** Accuracy improved (clean 80–82%, noisy
71–75%) but no peak in either curve. Cause: train error hits 0.00 at **h=16**
(562 params vs 500 examples), so only 5 sweep points sit below the threshold — and
those 5 swing 7 points (32.68, 33.45, 26.67, 31.47, 32.83) because tiny binary models
sometimes collapse to predicting one class. The underparameterized branch was pure
noise.

**Conclusion from Trials 2–5:** the effect was ~3 points in *every* N=500
configuration while seed noise is ~1.5. Feature count and class count were never the
binding constraint — **N=500 was**. The threshold arrives too early to leave room for
the first descent.

---

## Trial 6 — 40 features, N=4000 / 12000 test, binary (0 vs 3) ✅

Back to the original sample count, binary task, full 40 features. Added `train_loss`
logging to verify convergence rather than assuming it.

| | min | peak | end | rise |
|---|---|---|---|---|
| noisy | 9.67 @ h=9 | **16.79 @ h=36** | 9.75 @ h=300 | **+7.12 (~21 SE)** |
| clean | — | **none** | 0.48 @ h=300 | — |

**Best result of the project.** Textbook shape: descends to 9.67, peaks at 16.79,
recovers to 9.75 — right back to the first minimum. The clean control is monotone with
no bump at all (99.5% final accuracy), so **label noise is again the sole cause**, as
in Trial 1 and unlike everything at N=500.

**Convergence, from the new loss column:**

| region | train loss | state |
|---|---|---|
| noisy, h ≤ 21 | 0.58 → 0.14 | underfitting, capacity-limited |
| noisy, h ≥ 27 | 6.9e-3 → 3.3e-4 | interpolating |
| clean, h ≥ 9 | ≤ 7e-4 | interpolating |

The peak sits entirely inside the converged region — not an artifact of the fixed
500-epoch budget. Note the clean curve interpolates at h=9 while the noisy needs h=27:
memorizing corrupted labels costs ~4× the capacity.

**Cost:** peak at 2882 params, interesting region ~500–4000. Expensive for a QNN
again — but this is a curve worth reproducing.

---

## Trial 7 — PCA to 10 dims, binary (0 vs 3) ✅ **← current baseline**

The key move for QNN feasibility. Earlier we cut input size by *resampling* the signal
to fewer points (Trial 2), which destroyed it. PCA instead keeps the highest-variance
directions of the full 40-dim data.

`src/reduce_dim.py` + `config/pca_config.json`. Fits mean and components on **train
only**, applies both to test. numpy SVD, no sklearn. **82.8% of variance kept.**

Quick check before committing (h=30, 60 epochs) — resampling vs PCA at 10 dims:

| input | clean test err | noisy test err |
|---|---|---|
| 40 raw | 1.20 | 5.57 |
| **PCA-10** | **4.28** | **6.63** |
| resampled to 10 (Trial 2) | 71.9 | 76.1 |

Confirms the Trial 2 diagnosis: resampling threw away signal, PCA does not.

**Full sweep, extended to h=1500** (original 19 sizes plus 400/556/774/1077/1500, so
earlier points stay comparable):

| | min | peak | end @ h=1500 |
|---|---|---|---|
| noisy | **6.63 @ h=7** | **20.16 @ h=47** | 14.03 |
| clean | 4.16 @ h=9 | none — flat ~4.2 | 3.37 |

**+13.5 point peak, the largest of the project.** Clean control monotone, so label
noise is again the sole cause.

Unlike Trial 6 (40 raw), the second descent **only recovers about half way** — it
plateaus near 14 from h≈1077 (2.27M params, 570× overparameterized) and never returns
to the 6.63 minimum. PCA-10 also interpolates later (h≈61 vs h≈27): 10 dimensions are
harder to shatter, so more capacity is needed to memorize 4000 noisy points.

---

## Reproducibility bug (found and fixed)

Two runs of identical code on identical data gave **different numbers at every point**:

```
h:        9     16     27     36     47
run 1:  6.78  11.39  16.72  16.78  19.93
run 2:  8.00  10.32  15.25  19.68  18.10
```

Differences up to 2.9 points; the peak moved from h=47 to h=36.

**Cause:** `run_sweep` never seeded torch. Model init and DataLoader shuffle draw from
the global RNG, which starts fresh each process. The `seed` in `data_config.json` only
controls *data generation*, not training.

**Fix** (`src/double_descent.py`): `SEED = 42` and `torch.manual_seed(SEED + int(h))`
before building each model — repeatable sweep, independent draw per size.

The *shape* of every earlier result stands (peaks are 7–13 points, far above the ~1.5
seed noise), but individual numbers from Trials 1–6 are not reproducible. Trial 7
numbers above are from the seeded run.

---

## Current state

**Baseline settled:** PCA-10 input, binary 0-vs-3, 4000 train / 12000 test,
`LABEL_NOISE = 0.27` (→ ~13.5% real flips with 2 classes), SGD lr=0.01 momentum=0.9,
batch 100, 500 epochs.

**Scripts:** `generate_data.py` (config-driven, `classes` selects any digit subset) →
`reduce_dim.py` (PCA) → `double_descent.py` (sweep) → `plot_results.py`.

**Results files:** `double_descent_nn_{noisy,clean}.csv` are the current seeded
PCA-10 run. Earlier trials preserved as `dd_20f_*`, `dd_40f_bin03_*`,
`dd_15f_10class_*`, `dd_15f_bin03_*`, `dd_pca10_*` (unseeded).

---

## QNN design — decisions so far (discussion, no code yet)

**Settled:**
- **10 qubits** (PCA-10 input). Each 5 qubits dropped is ~32× less simulation; 40
  qubits was never feasible.
- **Complexity knob = number of data re-uploading blocks.** Stacking trainable layers
  after a *single* encoding only re-weights coefficients within a fixed frequency
  spectrum, so capacity saturates. Re-uploading grows the spectrum itself.
- **Local readout** — a single ⟨Z⟩ on one qubit, not a global observable. This is the
  main barren-plateau defence; global cost functions plateau even at constant depth.
  Binary classification is what makes a one-qubit readout possible.
- **Initialize near identity** (identity-block or small-angle Gaussian), matters most
  at the large-block end of the sweep.

**Open:**
1. Capacity axis: raw parameter count, or effective dimension (Fisher-information
   based)? Affects what to record during the sweep, so decide before running.
2. Framework: PennyLane is the default; `lightning.qubit` with adjoint
   differentiation matters for speed.
3. **Gradient-variance diagnostic.** A barren plateau looks exactly like
   underfitting — train error stays high, no interpolation, no peak, and you wrongly
   conclude "QNNs don't show double descent". Measure Var[∂C/∂θ] across random inits
   at each block count; if it decays exponentially, results past that point are an
   optimization failure, not a generalization result.
4. Target: threshold at ~4000 params (= N). At 10 qubits and ~20 params/block that is
   ~200 blocks — likely still too deep. May need to revisit N, or accept the QNN runs
   at a smaller N than the NN baseline.

**Note on citations:** the barren-plateau literature referenced in discussion
(McClean 2018; Cerezo 2021 local vs global cost; Pesah 2021 QCNN; Holmes 2022
expressibility–trainability; Grant 2019 initialization; Schuld/Sweke/Meyer 2021 data
encoding and Fourier spectra; Pérez-Salinas 2020 re-uploading; Abbas 2021 effective
dimension) was cited from model memory, not looked up. **Verify author/year before
using any of it in the report.**
