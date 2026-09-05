"""Gradient supervision: barren-plateau landscape probe and a during-training trace.

A barren plateau is a property of the landscape, not the trajectory: at a randomly
chosen point the surface is flat to within numerical precision, so the optimizer never
moves. The right probe is therefore random sampling without training -- take the
variance of dC/dtheta_k over many fresh inits (the mean is ~0 by symmetry and tells you
nothing) and watch for exponential decay in B.

Run in float64. float32 cannot resolve a gradient of 1e-8, which is exactly the regime
being measured.
"""

import numpy as np
import torch
import torch.nn as nn

from qnn import QNN

DEAD_REL = 1e-12   # variance below this fraction of the median is structural, not small


def landscape_probe(n_qubits, n_blocks, x, y, n_inits=100, dtype="complex128",
                    beta_init=1.0, seed=0):
    """Variance of each parameter's gradient over n_inits random initializations.

    Returns per-block variance plus a whole-circuit summary. Every parameter should
    have nonzero variance: an exact zero is structural (a parameter absent from the
    loss), never a plateau, and would otherwise be misread as the most severe plateau
    possible.
    """
    loss_fn = nn.CrossEntropyLoss()
    grads = []

    for i in range(n_inits):
        torch.manual_seed(seed * 100_000 + i)
        model = QNN(n_qubits, n_blocks, beta_init=beta_init, dtype=dtype,
                    use_checkpoint=True)
        model.train()
        model.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        grads.append(model.theta.grad.detach().clone())

    g = torch.stack(grads).double().numpy()           # (n_inits, B, 2, n_qubits)
    var = g.var(axis=0)                               # (B, 2, n_qubits)

    # A structurally dead parameter lands at floating-point roundoff, not bit-exact
    # zero: measured at ~1e-32 in variance against ~1e-4 for a live one, 28 orders
    # apart. Testing `== 0.0` never fires, so the threshold has to be relative.
    n_dead = int((var < DEAD_REL * np.median(var)).sum())
    k = (n_blocks // 2, 0, 0)                         # canonical single-parameter probe
    return {
        "n_blocks": n_blocks,
        "n_inits": n_inits,
        "var_per_block": var.reshape(n_blocks, -1).mean(axis=1),
        "var_mean": float(var.mean()),
        "var_median": float(np.median(var)),
        "var_single_k": float(var[k]),
        "abs_grad_median": float(np.median(np.abs(g))),
        "n_dead": n_dead,
    }


def assert_no_dead_parameters(probe):
    """The design guarantees every parameter is live. Fail loudly if that breaks."""
    if probe["n_dead"]:
        raise AssertionError(
            f"{probe['n_dead']} parameters have roundoff-level gradient variance at "
            f"B={probe['n_blocks']} (< {DEAD_REL:g} x the median). That is structural, "
            f"not a plateau -- the readout "
            f"or the block layout has regressed. Check QNN_DESIGN.md finding 1."
        )


def grad_norm(model, x, y, loss_fn=None):
    """L2 norm of the gradient at the current parameters, on one batch."""
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    model.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    sq = sum(float((p.grad ** 2).sum()) for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    return sq ** 0.5, float(loss.detach())


def write_probe_csv(path, rows):
    """One row per (B, block index) so the decay in depth is directly plottable."""
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_blocks", "block_index", "var", "var_mean_circuit",
                    "var_single_k", "abs_grad_median", "n_dead"])
        for r in rows:
            for i, v in enumerate(r["var_per_block"]):
                w.writerow([r["n_blocks"], i, f"{v:.6e}", f"{r['var_mean']:.6e}",
                            f"{r['var_single_k']:.6e}", f"{r['abs_grad_median']:.6e}",
                            r["n_dead"]])
    return path
