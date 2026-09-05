"""Hand-rolled torch statevector QNN with a local-sum readout, plus the NN control.

Not PennyLane: at 10 qubits the statevector is 1024 amplitudes, so per-gate dispatch
overhead dominates the arithmetic. The RZ layer and the CZ ring are both diagonal in
the computational basis, so each applies as a single elementwise multiply over the
whole register -- 22 tensor ops per block instead of 40.

Readout is m = mean_j <Z_j> over all qubits, times a trainable scale. Every parameter
influences its own qubit's term, so no parameter has an identically-zero gradient at
any depth. See QNN_DESIGN.md.
"""

import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

DTYPES = {"complex64": (torch.complex64, torch.float32),
          "complex128": (torch.complex128, torch.float64)}


def basis_signs(n, dtype):
    """(2**n, n) matrix of Z eigenvalues: +1 where bit q is 0, -1 where it is 1.

    Qubit 0 is the most significant bit, matching the reshape order in apply_gate.
    """
    idx = torch.arange(2 ** n)
    bits = torch.stack([(idx >> (n - 1 - q)) & 1 for q in range(n)], dim=1)
    return (1 - 2 * bits).to(dtype)


def cz_ring_pairs(n):
    """Neighbour pairs of the CZ ring. Below n=3 a ring degenerates, so use a chain:
    at n=2 the wraparound would apply CZ(0,1) twice, which is the identity."""
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    return [(q, (q + 1) % n) for q in range(n)]


def cz_ring_diag(n, dtype):
    """Diagonal of a full CZ ring: (-1) ** sum_pairs b_a b_c."""
    idx = torch.arange(2 ** n)
    bits = torch.stack([(idx >> (n - 1 - q)) & 1 for q in range(n)], dim=1)
    pairs = cz_ring_pairs(n)
    if not pairs:
        return torch.ones(2 ** n, dtype=dtype)
    expo = sum(bits[:, a] * bits[:, c] for a, c in pairs)
    return (1 - 2 * (expo % 2)).to(dtype)


def ry_matrix(angle, cdtype):
    """RY rotation matrix. Accepts a scalar angle -> (2,2), or (batch,) -> (batch,2,2)."""
    h = angle / 2
    c, s = torch.cos(h), torch.sin(h)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2).to(cdtype)


def apply_gate(psi, q, g, n):
    """Apply a single-qubit gate on wire q to a batched statevector."""
    left, right = 2 ** q, 2 ** (n - 1 - q)
    v = psi.reshape(psi.shape[0], left, 2, right)
    eq = "bij,bljr->blir" if g.dim() == 3 else "ij,bljr->blir"
    return torch.einsum(eq, g, v).reshape(psi.shape[0], -1)


def rz_layer_phase(theta_q, signs):
    """Diagonal of RZ(theta_q) applied to every qubit at once. theta_q is (n,)."""
    expo = signs @ theta_q
    return torch.polar(torch.ones_like(expo), -0.5 * expo)


def expect_z(psi, signs):
    """<Z_q> for every qubit at once -> (batch, n)."""
    return (psi.real ** 2 + psi.imag ** 2) @ signs


class QNN(nn.Module):
    """B data re-uploading blocks; capacity knob is B. 20*B + 1 parameters, all live.

    One block: RY(x_j) encode -> RZ(theta) -> RY(theta) per qubit -> CZ ring.
    The CZ ring is omitted in the final block: it is diagonal, every Z_j is diagonal,
    so that layer is exactly the identity as far as the readout is concerned. Dropping
    it removes a wasted layer of two-qubit gates and changes no prediction.
    """

    def __init__(self, n_qubits, n_blocks, beta_init=1.0, dtype="complex64",
                 use_checkpoint=True):
        super().__init__()
        self.n, self.b = n_qubits, n_blocks
        self.cdtype, rdtype = DTYPES[dtype]
        self.use_checkpoint = use_checkpoint
        self.theta = nn.Parameter(torch.rand(n_blocks, 2, n_qubits, dtype=rdtype)
                                  * 2 * math.pi)
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=rdtype))
        self.register_buffer("signs", basis_signs(n_qubits, rdtype))
        self.register_buffer("mean_sign", self.signs.mean(dim=1))
        self.register_buffer("cz", cz_ring_diag(n_qubits, rdtype))

    def _block_core(self, psi, theta_b, signs, cz, enc):
        """One block. signs and cz arrive as arguments, never as closed-over buffers:
        under non-reentrant checkpointing a buffer reached through a closure is
        accounted differently on forward and on recomputation, which raises
        "A different number of tensors was saved" for every B >= 2."""
        for q in range(self.n):
            psi = apply_gate(psi, q, enc[q], self.n)
        psi = psi * rz_layer_phase(theta_b[0], signs)
        for q in range(self.n):
            psi = apply_gate(psi, q, ry_matrix(theta_b[1, q], self.cdtype), self.n)
        return psi if cz is None else psi * cz

    def _block(self, psi, theta_b, enc, apply_cz):
        """Direct, uncheckpointed path -- used in eval and by the test suite."""
        return self._block_core(psi, theta_b, self.signs,
                                self.cz if apply_cz else None, enc)

    def _ckpt_cz(self, psi, theta_b, signs, cz, *enc):
        return self._block_core(psi, theta_b, signs, cz, enc)

    def _ckpt_no_cz(self, psi, theta_b, signs, *enc):
        return self._block_core(psi, theta_b, signs, None, enc)

    def forward(self, x):
        batch = x.shape[0]
        psi = torch.zeros(batch, 2 ** self.n, dtype=self.cdtype, device=x.device)
        psi[:, 0] = 1.0
        enc = [ry_matrix(x[:, q], self.cdtype) for q in range(self.n)]

        for b in range(self.b):
            last = b == self.b - 1
            if self.use_checkpoint and self.training:
                if last:
                    psi = checkpoint(self._ckpt_no_cz, psi, self.theta[b], self.signs,
                                     *enc, use_reentrant=False)
                else:
                    psi = checkpoint(self._ckpt_cz, psi, self.theta[b], self.signs,
                                     self.cz, *enc, use_reentrant=False)
            else:
                psi = self._block(psi, self.theta[b], enc, not last)

        probabilities = psi.real.square() + psi.imag.square()
        m = probabilities @ self.mean_sign
        return self.beta * torch.stack([m, -m], dim=1)


def make_nn(n_hidden, input_size, n_classes=2):
    """Matched classical control: the same two-hidden-layer MLP as the NN baseline."""
    return nn.Sequential(
        nn.Linear(input_size, n_hidden), nn.ReLU(),
        nn.Linear(n_hidden, n_hidden), nn.ReLU(),
        nn.Linear(n_hidden, n_classes),
    )


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
