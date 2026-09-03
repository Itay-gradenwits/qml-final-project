# QNN design — Ziv's working copy

Revision of the 2026-08-26 design. Kept in `ziv_design/` so it does not collide with a
partner's copy. Original: [../QNN_DESIGN.md](../QNN_DESIGN.md). Experiment history and
the NN baseline this builds on: [../EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md).

**Claim:** does the QNN also show double descent? Not a fine-grained NN-vs-QNN
comparison — just whether the phenomenon appears.

**Budget:** one overnight run per sweep. Deadline ~2026-09-02.

---

## Changes from the 08-26 draft

Reviewed 2026-09-01. Nothing in the circuit topology changed; four things were found
that the draft either got wrong or left underspecified.

| # | Finding | Status |
|---|---|---|
| 1 | The last **five** blocks carry dead parameters — 50 of them, not 18 as first counted | **resolved by the readout change** |
| 2 | Bounded ⟨Z⟩ readout puts a floor of ≈0.127 under the cross-entropy | **resolved: trainable β** |
| 3 | "Per-component standardize → [−π, π]" names two incompatible operations | **resolved: standardize, clip 3σ, scale** |
| 4 | Model classes are not nested in B, unlike the NN's hidden width | **new, needs a conscious choice** |
| 5 | Compute estimate suggests the sweep does not fit one overnight run | **open — the pilot must measure it** |
| 6 | Local-sum readout replaces ⟨Z₀⟩, making every parameter live at every depth | **new, implemented** |

---

## The design

| | |
|---|---|
| Data | PCA-10, binary 0-vs-3, 4000 train / 12000 test, `LABEL_NOISE=0.27`, same noise seed so both models see identical corrupted labels |
| Input scaling | per-component standardize, clip at ±3σ, scale so ±3σ → ±π; fit on train only; **same arrays fed to the NN control** |
| Qubits | 10, one per PCA component |
| Capacity knob | number of data re-uploading blocks, B |
| One block | `RY(xᵢ)` encode → `RZ(θ₁)` → `RY(θ₂)` per qubit → ring of CZ = **20 params/block** |
| Readout | **local sum**: `m = mean_j ⟨Z_j⟩` over all 10 qubits → `β·[+m, −m]` logits → CrossEntropyLoss, with `β` trainable. Fixed 1/10 weights, not trainable |
| Init | uniform [0, 2π] |
| Framework | hand-rolled torch statevector simulator, backprop, batched, block-checkpointed |
| Optimizer | tuned per model class, both documented |
| Epochs | 500, `train_loss` logged |
| Gradients | Var[∂C/∂θₖ] over ~100 random inits (one component + mean across components), plus final grad norm |
| Sweep | pilot B = 1, 4, 16, 64 → then the real sweep around the measured threshold |
| Control | matched NN at the identical setting, reusing `fit()` |

### One block, drawn (4 of the 10 qubits shown)

```text
        ── ENCODE ──   ── TRAINABLE ──    ── ENTANGLE ──
q0 ──── RY(x₀) ────── RZ(θ₁) ─ RY(θ₂) ──── ●───────────● ──
q1 ──── RY(x₁) ────── RZ(θ₃) ─ RY(θ₄) ──── Z──●────────│ ──
q2 ──── RY(x₂) ────── RZ(θ₅) ─ RY(θ₆) ─────── Z──●─────│ ──
q3 ──── RY(x₃) ────── RZ(θ₇) ─ RY(θ₈) ────────── Z─────Z ──
                                            └── ring of CZ ─┘
```

Per block: 20 trainable params, 40 gates, ~5 layers of depth. B blocks → 20B params
nominal (see finding 1 for the effective count).

---

## Why these choices

**Data re-uploading, not stacked trainable layers.** A circuit's output as a function
of x is a Fourier series whose *frequencies* are fixed by the encoding. Trainable
layers after a single encoding only re-weight coefficients within that fixed spectrum —
capacity saturates, train error plateaus above zero, and we would never interpolate.
Re-injecting x between layers grows the spectrum itself (L encodings → frequencies up
to L). Closest classical analogy: a skip connection re-injecting the input at every
layer.

**Why `RZ` and `RY` as the trainable gates.** Three reasons, in increasing order of
how much they actually justify the choice:

1. *Adjacency.* The encoding is `RY(x)`, and same-axis rotations compose additively —
   `RY(a)·RY(b) = RY(a+b)`. A trainable `RY` touching the encoding is a learnable data
   offset, not a learnable function. This constrains **order**, not identity: `RZ` then
   `RY` is fine, `RY` then `RZ` collapses identically, and `RX` would serve as well as
   `RZ` in the first slot (they differ by a Z-basis change). The rule is "not the
   encoding axis, adjacent to the encoding."
2. *Euler completeness.* In matrix form one qubit per block applies
   `RY(θ₂)·RZ(θ₁)·RY(x)` — a Y-Z-Y Euler decomposition. Three angles about two
   alternating axes span SU(2): the data takes one Euler angle, the two trainable
   parameters take the other two. The single-qubit layer is therefore as expressive as
   it can be given that x enters as an `RY` angle, with no wasted parameter.
3. *Phases.* `RY` and `CZ` are both real. A circuit of only those, from |0⟩, keeps the
   statevector real and confines us to real orthogonal operations — strictly smaller
   than SU(2ⁿ). `RZ` is what introduces complex amplitudes.

What the gate choice does **not** affect: the Fourier spectrum. Frequencies come from
the encoding generator alone. Gate choice decides which coefficients inside that
spectrum are reachable, not how wide it is.

Alternatives considered:

| Trainable gates per qubit | Params/block | Trade |
|---|---|---|
| `RZ` only | 10 | 2× finer resolution on the capacity axis, half the cost per block; but a 1-parameter single-qubit layer, less expressivity per unit depth |
| **`RZ`, `RY`** | **20** | Euler-complete given the data angle. Standard hardware-efficient ansatz |
| `RZ`, `RY`, `RZ` | 30 | Full SU(2) at each *fixed* x — the trailing `RZ` is not absorbable, since it meets the next block's `RY(x)`. Coarser capacity axis, 50% more cost |

**Block ordering: RZ before RY.** Follows from reason 1 above. Same parameter count,
actually useful. *(An earlier draft had the broken ordering; caught while drawing the
circuit.)*

**Input scaling is mandatory, not cosmetic.** Raw PCA output spans [−8.21, 9.75] with
per-component std from 3.11 down to 0.92. `RY` is 2π-periodic, so those values wrap
~1.5× and distinct inputs alias onto identical rotations. Per-component rescaling also
stops component 10 from becoming a near-dead qubit. [−π, π] is the right target range
because `RY(x)|0⟩ = cos(x/2)|0⟩ + sin(x/2)|1⟩` is injective on exactly that interval.

**Ring of CZ, not all-to-all.** Without entanglement the model factorizes into 10
independent single-qubit functions and cannot represent feature interactions. Ring is
the mildest topology that still connects every qubit; all-to-all is more expressive but
flattens the landscape faster.

**Local readout.** Single-qubit ⟨Z⟩ rather than a global observable — global cost
functions produce barren plateaus even at constant depth. Binary classification is what
makes a one-qubit readout possible.

**Uniform init, not near-identity.** Near-identity init lowers *effective* capacity at
initialization — the model starts closer to a shallow circuit than its parameter count
implies, which would confound the very axis we are measuring. Kept as a fallback if
gradient logging shows plateaus killing the large-B end.

**backprop on `default.qubit`, not adjoint on `lightning.qubit`.** parameter-shift is
out entirely (2 evaluations per parameter; we have thousands). Between the other two:
each sample has different encoding angles, so a batch of 100 is 100 *different*
circuits. `default.qubit` + torch broadcasts all 100 into one vectorized call, while
`lightning` + adjoint runs them one at a time across the Python/C++ boundary. At 10
qubits the statevector is only 1024 numbers, so per-call overhead dominates gate cost
and batching wins; lightning would win above ~18 qubits. Caveat: backprop stores
intermediates, ~640 MB at B=200 — adjoint is the fallback if memory binds.

**Optimizer tuned per model class.** Forcing the NN's SGD onto the QNN could produce a
false negative, which is worse than a mismatched hyperparameter. Caveat to record: the
second descent is usually attributed to SGD's implicit bias toward minimum-norm
interpolators, so the optimizer is not entirely outside the phenomenon. Acceptable for
the current claim; it would matter if we later tried to explain *why* the curves differ.

---

## Finding 1 — the last block is nearly dead

Two facts about the readout, both provable rather than empirical:

- `CZ` is diagonal in the computational basis and so is `Z₀`. Diagonal operators
  commute, so `C†Z₀C = Z₀`: **the final CZ ring cannot change ⟨Z₀⟩ at all.**
- A local unitary on qubit j ≠ 0 leaves qubit 0's reduced density matrix unchanged
  (`tr_{≠0}(U ρ U†) = U₀ tr_{≠0}(ρ) U₀†`). With the CZ ring already shown to be inert,
  every rotation in the final block on qubits 1–9 — **including their encodings** — is
  invisible to the readout.

Only qubit 0's `RY(x₀)`, `RZ(θ₁)`, `RY(θ₂)` survive in the last block.

**Consequence A — the dead set is bigger than first counted.** The correct way to see it
is to push `Z₀` backwards through the circuit and ask which qubits it touches. `Z` is
diagonal and so is `CZ`, so the final ring widens nothing. An `RY` layer converts `Z`
into an `X` component, and only *then* can a `CZ` ring spread it — one ring step per
block. So the deadness fades gradually rather than stopping after one block:

| Block, counting back | Qubits in support | Live params | Dead |
|---|---|---|---|
| B (last) | 1 | 2 | 18 |
| B−1 | 3 | 6 | 14 |
| B−2 | 5 | 10 | 10 |
| B−3 | 7 | 14 | 6 |
| B−4 | 9 | 18 | 2 |
| B−5 and earlier | 10 | 20 | 0 |

Total **50** dead parameters for B ≥ 6, saturating there because nothing on a 10-ring is
more than five hops from qubit 0. Effective parameters are `20B − 50`:

| B | nominal | effective |
|---|---|---|
| 1 | 20 | **2** |
| 2 | 40 | **8** |
| 4 | 80 | **32** |
| 16 | 320 | 270 |
| 200 | 4000 | 3950 |

Negligible at the top, 5x wrong at the bottom — and the bottom is where the first
minimum lives. An earlier draft of this section said 18 dead and `20B − 18`; both were
undercounts.

**Consequence B — the lightcone is one block shorter than it looks.** Effective
entangling layers = B − 1, so **B ≥ 6 before the readout can see all ten features**. At
B = 1 the model is a single-qubit function of x₀ alone.

**Both consequences are removed by the readout change — see decision 6.** They are
recorded here because the gradient probe must never sample a structurally dead
parameter: an exact zero reads as the most severe barren plateau possible and is not one.

## Finding 2 — the readout puts a floor under the loss

With logits `[z, −z]` and z = ⟨Z₀⟩ ∈ [−1, 1], the logit gap is at most 2. So:

- best achievable cross-entropy per sample = `ln(1 + e⁻²) ≈ 0.1269`
- maximum softmax confidence = `1/(1 + e⁻²) ≈ 0.881`

The NN's convergence test from Trial 6 — train loss ≤ 7e-4 means interpolating — is
meaningless against a floor 400× higher. Train *error* can still reach 0.00; train
*loss* cannot approach 0.

Options:

- **(a) trainable scale β on the expectation**, logits `β·[z, −z]`. One parameter,
  negligible against 20B. Restores comparability with the NN's loss, and stops the
  gradient being squashed by a permanently under-confident output. *Recommended.*
- (b) keep the readout as-is and switch the interpolation criterion to train error = 0.
  Simpler, but loses the loss column as a convergence diagnostic and leaves the
  softmax saturation in place.

---

## Open decision 3 — what "rescale to [−π, π]" means

Standardizing gives mean 0 and std 1 with an unbounded range; min-max gives a bounded
range with no variance control. The draft asked for both, which is not one operation.

| Route | Problem |
|---|---|
| per-component min-max to [−π, π] | outlier-driven; test points outside the train range wrap and alias |
| standardize, then scale by a constant | only probabilistically bounded; needs an explicit clip |

Either way there is a real cost: equalizing all ten components to the same angular
range is what prevents a dead qubit on component 10, but it also amplifies the
lowest-variance direction (std 0.92) to parity with the first (std 3.11), partly
undoing the ranking PCA just established. Whichever is chosen, record it — the same
arrays go to the NN control, so this affects both curves.

---

## Open decision 4 — the model classes are not nested in B

In the NN, `h` and `h+1` are nested: zero the extra unit and the smaller model is
recovered, so train error is monotone in capacity. Here, zeroing every θ in the last
block leaves `RY(x)` and a `CZ` ring behind, which is not the identity. **B+1 blocks
does not contain B blocks.**

Consequence: train error need not be monotone in B, and "capacity" is a looser notion
along this axis than along the NN's.

Making it nestable requires a trainable coefficient on the encoding (`RY(wᵢxᵢ)`, so
w = 0 removes it) and parametrized entanglers (`CRZ(φ)`, so φ = 0 is the identity).
That is a different circuit with more parameters per block.

Recommendation: accept non-nesting, and locate the threshold by where train error first
reaches 0 rather than assuming monotonicity. Document it as a stated difference from
the classical sweep rather than discovering it as a wobble in the plot.

---

## Open decision 5 — the compute probably does not fit

Back of envelope, so a reason to measure rather than a conclusion. 40 gate ops per
block. If the threshold lands near 20B ≈ 4000 then B ≈ 200, i.e. ~8000 gate
applications per forward pass. At 10 qubits the statevector is 1024 amplitudes, so
Python/dispatch cost dominates the arithmetic. At 30–60 µs per gate that is roughly a
second per batch; 40 batches × 500 epochs ≈ 20k steps ≈ **5–7 hours for one sweep
point.** A 20-point geometric sweep is tens of hours, doubled for the clean control.

Two levers, both architecture-adjacent and worth deciding before the pilot:

- **Batch 100 → 1000.** Cuts step count 10× at almost no extra cost per step, since a
  1024-amplitude statevector times batch 1000 is still tiny. Changes optimization
  dynamics, so it interacts with the "optimizer tuned per model class" decision, and
  the NN control's `fit()` hardcodes batch 100.
- **Hand-rolled torch simulator instead of PennyLane.** Both the `RZ` layer and the
  `CZ` ring are diagonal, so each applies as a single elementwise multiply over the
  whole register. That takes 40 gate ops per block down to about 22, on top of removing
  PennyLane's per-gate overhead. Costs implementation time and a correctness check.

The pilot must report wall-clock and peak memory per B, not just error.

---

---

## Decision 6 — local-sum readout (implemented)

`m = (1/10) Σ_j ⟨Z_j⟩`, then `logits = β·[m, −m]`.

Every qubit is measured, so a rotation on qubit j always moves its own term. There is no
reachability condition left to fail: **all 20B parameters are live at every depth**, with
no truncation and no special cases.

| B | live with ⟨Z₀⟩ | live with local sum |
|---|---|---|
| 1 | 2 / 20 | 20 / 20 |
| 2 | 8 / 40 | 40 / 40 |
| 4 | 32 / 80 | 80 / 80 |
| 200 | 3950 / 4000 | 4000 / 4000 |

Three things this is not. It is **not a global observable**: each term acts on one qubit,
so the barren-plateau protection that motivated a local readout is intact. Parity of ten
qubits — what a CNOT pooling tree computes — *is* global, weight-10, and was rejected for
that reason. It is **not extra hardware cost**: one computational-basis shot already
yields all ten bits. It is **not a classical head**: the ten weights are fixed at 1/10,
so the capacity axis stays purely quantum.

It also fixes the feature-starvation problem. At B = 1 every feature reaches its own
term, so the model sees all ten PCA components instead of one — the low-B end becomes a
genuine small-capacity regime rather than a cannot-see-the-data regime. The cost: at
B = 1 the model is a sum of ten independent single-feature functions, an additive model
with no feature interactions, which arrive as B grows.

Attribution: the local-versus-global cost distinction is Cerezo et al.; the sum readout
itself is ordinary practice in variational classifiers and needs no citation. Note that
⟨Z₀⟩ was *already* local by that criterion — the reason to switch is the dead
parameters, which is the lightcone algebra above and not a barren-plateau result.

## Gradient logging — what and why

A barren plateau is a property of the *landscape*, not of the trajectory: at a randomly
chosen point the surface is flat to within numerical precision. Training starts at a
random point, so if the gradient there is ~1e-8 the optimizer never moves. Random
sampling is the right probe because the plateau covers almost all of parameter space.

Measurement: fix one parameter index k, initialize randomly **without training**,
record the scalar ∂C/∂θₖ; repeat over ~100 random inits; take the **variance** (the
mean is ~0 by symmetry, so it tells you nothing). Exponential decay of that variance
in B is the barren-plateau signature.

Why it earns its place: high train error with no peak has two possible causes — the
circuit genuinely cannot express the function (a real result), or gradients vanished so
training never found it (an artifact). Train error alone cannot separate them, and the
second would make us write "QNNs don't show double descent" when we merely failed to
optimize. Necessary but not sufficient: healthy init gradients don't guarantee
trainability.

`final_grad_norm` after 500 epochs separates "still learning when cut off" from
"genuinely stuck".

**Do not pick k from the last block** — by finding 1, at least 18 of those 20 have
identically zero gradient, which would read as a barren plateau and is not one.

---

## Assumption dropped

An earlier draft assumed the QNN threshold sits at ~4000 params (= N), implying ~200
blocks, and treated that as a feasibility problem to solve in advance. That
extrapolates the NN's params-vs-N rule to a QNN, where a "parameter" is not the same
object and effective capacity per parameter may differ entirely. **The threshold is to
be measured by the pilot, not assumed.**

---

## Build order (implemented, unrun)

1. Input rescaling — `data.py` (`AngleScaler`)
2. QNN as an `nn.Module` returning 2 logits — `qnn.py`
3. Correctness checks — `test_qnn.py`: closed form for one qubit, dense-matrix
   cross-check at n=3, B=1 additivity, no-dead-parameters, overfit-24-points
4. Sweep with a model argument + gradient columns — `sweep.py`
5. Pilot B = 1, 4, 16, 64 — `sweep.py --pilot`, reports wall-clock and peak memory
6. Real sweep + clean control + matched NN control, then `plot.py` for the verdict

See [README.md](README.md) for the run order. **`test_qnn.py` passes 8/8; no sweep has
been run yet.** The lightcone table in finding 1 was confirmed numerically block by
block at B = 1, 2, 3, 4, 6, 8, including saturation at 50 dead for B ≥ 6. Dead
parameters measure ~1e-16 against ~1e-1 for live ones — roundoff, not bit-exact zero,
which is why the probe's dead-parameter check uses a relative threshold.

---

## Named risks

- The threshold may sit at a depth that is untrainable or too slow. Then the
  deliverable becomes *why*, and the gradient logging is what supports that.
- The QNN may not train with the NN's optimizer, costing a tuning round.
- The sweep may not fit the overnight budget even after the levers in decision 5.

---

## Environment note

Checked 2026-09-01 on the project machine (Apple M2, 8-core):

- No `.venv`, no `data/`, no `results/` — all gitignored and absent. Nothing from
  Trials 1–7 is on disk; the pipeline has to be re-run to regenerate it.
- Only system Python **3.9.6**. `requirements.txt` pins `numpy==2.5.2`, which needs
  Python ≥ 3.11, so the current interpreter cannot install the existing requirements.
- PennyLane is not installed. Neither is matplotlib, although `src/plot_results.py`
  imports it — `requirements.txt` is missing that entry.
- Node/npm/npx and Homebrew are not installed either (unrelated to this work, but it
  rules out any npm-based tooling).

Nothing is runnable until a Python ≥3.11 toolchain, a venv, and the dependencies are in
place, and the data is regenerated via `generate_data.py` → `reduce_dim.py`.

---

**Note on citations:** the barren-plateau literature referenced in discussion
(McClean 2018; Cerezo 2021 local vs global cost; Pesah 2021 QCNN; Holmes 2022
expressibility–trainability; Grant 2019 initialization; Schuld/Sweke/Meyer 2021 data
encoding and Fourier spectra; Pérez-Salinas 2020 re-uploading; Abbas 2021 effective
dimension) was cited from model memory, not looked up. **Verify author/year before
using any of it in the report.**
