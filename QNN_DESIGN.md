# QNN design

Settled in a grilling session on 2026-08-26. No code written yet.
Experiment history and the NN baseline this builds on: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).


**Claim:** does the QNN also show double descent? Not a fine-grained NN-vs-QNN
comparison — just whether the phenomenon appears.

**Budget:** one overnight run per sweep. Deadline ~2026-09-02.

### The design

| | |
|---|---|
| Data | PCA-10, binary 0-vs-3, 4000 train / 12000 test, `LABEL_NOISE=0.27`, same noise seed so both models see identical corrupted labels |
| Input scaling | per-component standardize → [−π, π], fit on train only; **same arrays fed to the NN control** |
| Qubits | 10 |
| Capacity knob | number of data re-uploading blocks, B |
| One block | `RY(xᵢ)` encode → `RZ(θ₁)` → `RY(θ₂)` per qubit → ring of CZ = **20 params/block** |
| Readout | ⟨Z⟩ on qubit 0 → `[+z, −z]` logits → CrossEntropyLoss (same loss as the NN) |
| Init | uniform [0, 2π] |
| Framework | PennyLane `default.qubit`, torch interface, **backprop**, batched |
| Optimizer | tuned per model class, both documented |
| Epochs | 500, `train_loss` logged |
| Gradients | Var[∂C/∂θₖ] over ~100 random inits (one component + mean across components), plus final grad norm |
| Sweep | pilot B = 1, 4, 16, 64 → then the real sweep around the measured threshold |
| Control | matched NN at the identical setting, reusing `fit()` |

### One block, drawn (4 qubits shown; we use 10)

```text
        ── ENCODE ──   ── TRAINABLE ──    ── ENTANGLE ──
q0 ──── RY(x₀) ────── RZ(θ₁) ─ RY(θ₂) ──── ●───────────● ──
q1 ──── RY(x₁) ────── RZ(θ₃) ─ RY(θ₄) ──── Z──●────────│ ──
q2 ──── RY(x₂) ────── RZ(θ₅) ─ RY(θ₆) ─────── Z──●─────│ ──
q3 ──── RY(x₃) ────── RZ(θ₇) ─ RY(θ₈) ────────── Z─────Z ──
                                            └── ring of CZ ─┘
```

Per block: 20 trainable params, 40 gates, ~5 layers of depth. B blocks → 20B params.

### Why these choices

**Data re-uploading, not stacked trainable layers.** A circuit's output as a function
of x is a Fourier series whose *frequencies* are fixed by the encoding. Trainable
layers after a single encoding only re-weight coefficients within that fixed spectrum —
capacity saturates, train error plateaus above zero, and we would never interpolate.
Re-injecting x between layers grows the spectrum itself (L encodings → frequencies up
to L). Closest classical analogy: a skip connection re-injecting the input at every
layer.

**Block ordering: RZ before RY.** The encoding is `RY(x)`. Same-axis rotations compose
additively — `RY(x)·RY(θ) = RY(x+θ)` — so a trainable RY placed directly after the
encoding is nothing but a data offset and adds no expressivity. Putting RZ first
prevents the collapse. Same parameter count, actually useful. *(An earlier draft of
this design had the broken ordering; caught while drawing the circuit.)*

**Input scaling is mandatory, not cosmetic.** Raw PCA output spans [−8.21, 9.75] with
per-component std from 3.11 down to 0.92. `RY` is 2π-periodic, so those values wrap
~1.5× and distinct inputs alias onto identical rotations. Per-component
standardization also stops component 10 from becoming a near-dead qubit.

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

### Gradient logging — what and why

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

### Assumption dropped

An earlier draft assumed the QNN threshold sits at ~4000 params (= N), implying ~200
blocks, and treated that as a feasibility problem to solve in advance. That
extrapolates the NN's params-vs-N rule to a QNN, where a "parameter" is not the same
object and effective capacity per parameter may differ entirely. **The threshold is to
be measured by the pilot, not assumed.**

### Build order (not started)

1. Input rescaling
2. QNN as an `nn.Module` returning 2 logits
3. Correctness check against a hand-computed small circuit
4. `run_sweep` takes a model-builder argument + gradient columns
5. Pilot B = 1, 4, 16, 64 — timing, memory, train error, gradient variance
6. Real sweep + matched NN control

### Named risks

- The threshold may sit at a depth that is untrainable or too slow. Then the
  deliverable becomes *why*, and the gradient logging is what supports that.
- The QNN may not train with the NN's optimizer, costing a tuning round.

### Environment note

PennyLane is **not installed** as of 2026-08-29 — only numpy and torch. Machine is an
8-core Apple M2.

**Note on citations:** the barren-plateau literature referenced in discussion
(McClean 2018; Cerezo 2021 local vs global cost; Pesah 2021 QCNN; Holmes 2022
expressibility–trainability; Grant 2019 initialization; Schuld/Sweke/Meyer 2021 data
encoding and Fourier spectra; Pérez-Salinas 2020 re-uploading; Abbas 2021 effective
dimension) was cited from model memory, not looked up. **Verify author/year before
using any of it in the report.**
