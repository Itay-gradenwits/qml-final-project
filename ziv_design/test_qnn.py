"""Correctness suite. Run this before trusting any sweep result.

    python test_qnn.py

Nothing here touches the dataset, so it runs the moment torch is installed. The
important tests are the brute-force comparison (validates the fast diagonal-layer
simulator against an independent dense-matrix implementation) and the two liveness
tests (validate the central claim of the readout redesign).
"""

import math

import numpy as np
import torch
import torch.nn as nn

from qnn import QNN, apply_gate, basis_signs, cz_ring_diag, expect_z, ry_matrix

TOL = 1e-6


def analytic_1q(x, t1, t2):
    """<Z> after RY(x) -> RZ(t1) -> RY(t2) on one qubit, derived by hand.

    RY(t2) RZ(t1) RY(x)|0>  =>  <Z> = cos(t2) cos(x) - sin(t2) sin(x) cos(t1)
    """
    return math.cos(t2) * math.cos(x) - math.sin(t2) * math.sin(x) * math.cos(t1)


def test_norm_preserved():
    m = QNN(6, 5, dtype="complex128", use_checkpoint=False)
    x = torch.rand(8, 6, dtype=torch.float64) * 2 * math.pi - math.pi
    with torch.no_grad():
        psi = torch.zeros(8, 2 ** 6, dtype=torch.complex128)
        psi[:, 0] = 1.0
        enc = [ry_matrix(x[:, q], torch.complex128) for q in range(6)]
        for b in range(5):
            psi = m._block(psi, m.theta[b], enc, b < 4)
        norms = (psi.abs() ** 2).sum(1)
    assert torch.allclose(norms, torch.ones(8, dtype=torch.float64), atol=1e-10), norms
    print("ok  norm preserved")


def test_single_qubit_analytic():
    """One qubit, one block: closed form. Also confirms RZ is not a no-op."""
    m = QNN(1, 1, dtype="complex128", use_checkpoint=False)
    for x, t1, t2 in [(0.3, 0.7, 1.1), (-2.0, 0.0, 0.4), (1.5, math.pi / 2, 0.9)]:
        with torch.no_grad():
            m.theta[0, 0, 0], m.theta[0, 1, 0] = t1, t2
            m.beta.fill_(1.0)
            got = m(torch.tensor([[x]], dtype=torch.float64))
        want = analytic_1q(x, t1, t2)
        assert abs(float(got[0, 0]) - want) < TOL, (x, t1, t2, got, want)
    assert abs(analytic_1q(1.5, math.pi / 2, 0.9)
               - math.cos(0.9) * math.cos(1.5)) < TOL, "RZ=pi/2 should kill the sin term"
    print("ok  single-qubit closed form")


def _brute_force(x, theta, n, n_blocks):
    """Independent dense-matrix simulator. Slow, obvious, no reshape tricks."""
    I2 = np.eye(2)

    def kron_at(mat, q):
        out = np.eye(1)
        for j in range(n):
            out = np.kron(out, mat if j == q else I2)
        return out

    def ry(a):
        return np.array([[math.cos(a / 2), -math.sin(a / 2)],
                         [math.sin(a / 2), math.cos(a / 2)]], dtype=complex)

    def rz(a):
        return np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]])

    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    czd = cz_ring_diag(n, torch.float64).numpy()
    for b in range(n_blocks):
        for q in range(n):
            psi = kron_at(ry(x[q]), q) @ psi
        for q in range(n):
            psi = kron_at(rz(theta[b, 0, q]), q) @ psi
        for q in range(n):
            psi = kron_at(ry(theta[b, 1, q]), q) @ psi
        if b < n_blocks - 1:
            psi = czd * psi

    signs = basis_signs(n, torch.float64).numpy()
    return (np.abs(psi) ** 2) @ signs


def test_against_brute_force():
    n, nb = 3, 2
    torch.manual_seed(7)
    m = QNN(n, nb, dtype="complex128", use_checkpoint=False)
    x = torch.rand(4, n, dtype=torch.float64) * 2 * math.pi - math.pi
    with torch.no_grad():
        m.beta.fill_(1.0)
        psi = torch.zeros(4, 2 ** n, dtype=torch.complex128)
        psi[:, 0] = 1.0
        enc = [ry_matrix(x[:, q], torch.complex128) for q in range(n)]
        for b in range(nb):
            psi = m._block(psi, m.theta[b], enc, b < nb - 1)
        fast = expect_z(psi, m.signs).numpy()

    th = m.theta.detach().numpy()
    for i in range(4):
        slow = _brute_force(x[i].numpy(), th, n, nb)
        assert np.allclose(fast[i], slow, atol=1e-9), (i, fast[i], slow)
    print("ok  fast simulator matches dense-matrix brute force")


def test_b1_is_additive():
    """At B=1 there is no effective entangling, so m is the mean of ten independent
    single-feature functions. Checked against the closed form, qubit by qubit."""
    n = 10
    torch.manual_seed(3)
    m = QNN(n, 1, dtype="complex128", use_checkpoint=False)
    x = torch.rand(1, n, dtype=torch.float64) * 2 * math.pi - math.pi
    with torch.no_grad():
        m.beta.fill_(1.0)
        got = float(m(x)[0, 0])
    th = m.theta.detach().numpy()
    want = np.mean([analytic_1q(float(x[0, q]), th[0, 0, q], th[0, 1, q])
                    for q in range(n)])
    assert abs(got - want) < 1e-9, (got, want)
    print("ok  B=1 is the average of ten single-feature functions")


def test_direct_mean_readout_matches_all_local_observables():
    """The optimized scalar readout must equal mean_j <Z_j> exactly."""
    n, nb = 5, 3
    torch.manual_seed(19)
    m = QNN(n, nb, dtype="complex128", use_checkpoint=False)
    x = torch.rand(7, n, dtype=torch.float64) * 2 * math.pi - math.pi
    with torch.no_grad():
        m.beta.fill_(1.0)
        got = m(x)[:, 0]
        psi = torch.zeros(7, 2 ** n, dtype=torch.complex128)
        psi[:, 0] = 1.0
        enc = [ry_matrix(x[:, q], torch.complex128) for q in range(n)]
        for b in range(nb):
            psi = m._block(psi, m.theta[b], enc, b < nb - 1)
        want = expect_z(psi, m.signs).mean(dim=1)
    assert torch.allclose(got, want, atol=1e-12)
    print("ok  direct mean-Z readout matches all local observables")


def test_no_dead_parameters():
    """The whole point of the local-sum readout: no parameter is absent from the loss."""
    loss_fn = nn.CrossEntropyLoss()
    for nb in (1, 2, 4):
        torch.manual_seed(11)
        m = QNN(10, nb, dtype="complex128", use_checkpoint=False)
        x = torch.rand(16, 10, dtype=torch.float64) * 2 * math.pi - math.pi
        y = torch.randint(0, 2, (16,))
        m.zero_grad(set_to_none=True)
        loss_fn(m(x), y).backward()
        g = m.theta.grad.abs()
        dead = int((g == 0).sum())
        assert dead == 0, f"B={nb}: {dead} of {g.numel()} parameters have zero gradient"
    print("ok  no dead parameters at B = 1, 2, 4")


def test_z0_readout_reproduces_the_lightcone_table():
    """Regression test on the analysis in QNN_DESIGN.md finding 1, not on the code.

    Under the old single-qubit readout, dead parameters should appear in the last five
    blocks in the pattern 18, 14, 10, 6, 2 counting back, saturating at 50 total for
    B >= 6. If this stops matching, the lightcone argument is wrong.

    Dead means roundoff-level, not bit-exact zero: measured at 1e-16..1e-18 against
    ~1e-1 for a live parameter.
    """
    loss_fn = nn.CrossEntropyLoss()
    tail = [18, 14, 10, 6, 2]

    for nb in (1, 2, 3, 4, 6, 8):
        torch.manual_seed(5)
        m = QNN(10, nb, dtype="complex128", use_checkpoint=False)
        x = torch.rand(16, 10, dtype=torch.float64) * 2 * math.pi - math.pi
        y = torch.randint(0, 2, (16,))

        psi = torch.zeros(16, 2 ** 10, dtype=torch.complex128)
        psi[:, 0] = 1.0
        enc = [ry_matrix(x[:, q], torch.complex128) for q in range(10)]
        for b in range(nb):
            psi = m._block(psi, m.theta[b], enc, b < nb - 1)
        z0 = expect_z(psi, m.signs)[:, 0]        # single-qubit readout, the old design
        m.zero_grad(set_to_none=True)
        loss_fn(torch.stack([z0, -z0], 1), y).backward()

        g = m.theta.grad.abs()
        dead = g < 1e-9 * float(g.max())
        got = [int(dead[b].sum()) for b in range(nb)]
        want = [0] * nb
        for i, d in enumerate(tail):
            if nb - 1 - i >= 0:
                want[nb - 1 - i] = d
        assert got == want, f"B={nb}: dead per block {got}, expected {want}"
        assert int(dead.sum()) == min(50, sum(tail[:nb])), f"B={nb} total"
    print("ok  Z0 readout reproduces the lightcone table (18,14,10,6,2 -> 50)")


def test_can_overfit_tiny():
    """Sanity on the optimizer and the trainable scale: 24 points must be memorized.
    If this fails, a flat sweep says nothing about capacity."""
    torch.manual_seed(1)
    m = QNN(10, 8, dtype="complex64", use_checkpoint=False)
    x = torch.rand(24, 10) * 2 * math.pi - math.pi
    y = torch.randint(0, 2, (24,))
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(600):
        opt.zero_grad(set_to_none=True)
        loss_fn(m(x), y).backward()
        opt.step()
    with torch.no_grad():
        err = float((m(x).argmax(1) != y).float().mean())
    assert err == 0.0, f"failed to memorize 24 points: train error {err:.2%}"
    print(f"ok  memorized 24 random-label points (beta -> {float(m.beta.detach()):.2f})")


def test_checkpointing_is_transparent():
    """Block checkpointing is a memory optimization and must change nothing.

    Regression test: closing over the cz buffer instead of passing it as an argument
    made every B >= 2 raise CheckpointError. B = 1 passed by accident, having no CZ
    layer, so a one-block smoke test does not cover this.
    """
    x = torch.rand(8, 10, dtype=torch.float64) * 2 * math.pi - math.pi
    y = torch.randint(0, 2, (8,))
    loss_fn = nn.CrossEntropyLoss()

    for nb in (1, 2, 5):
        outs, grads = [], []
        for cp in (False, True):
            torch.manual_seed(4)
            m = QNN(10, nb, dtype="complex128", use_checkpoint=cp)
            m.train()
            m.zero_grad(set_to_none=True)
            out = m(x)
            loss_fn(out, y).backward()
            outs.append(out.detach().clone())
            grads.append(m.theta.grad.clone())
        assert torch.allclose(outs[0], outs[1], atol=1e-12), f"B={nb} output differs"
        assert torch.allclose(grads[0], grads[1], atol=1e-12), f"B={nb} gradient differs"
    print("ok  checkpointing changes neither output nor gradient (B = 1, 2, 5)")


def test_param_count():
    for nb in (1, 7, 50):
        m = QNN(10, nb, use_checkpoint=False)
        want = 20 * nb + 1
        got = sum(p.numel() for p in m.parameters())
        assert got == want, (nb, got, want)
    print("ok  parameter count is 20B + 1")


if __name__ == "__main__":
    for fn in [test_norm_preserved, test_single_qubit_analytic,
               test_against_brute_force, test_b1_is_additive,
               test_direct_mean_readout_matches_all_local_observables,
               test_no_dead_parameters, test_z0_readout_reproduces_the_lightcone_table,
               test_checkpointing_is_transparent,
               test_param_count, test_can_overfit_tiny]:
        fn()
    print("\nall tests passed")
