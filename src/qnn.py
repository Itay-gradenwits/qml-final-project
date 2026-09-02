"""Data re-uploading QNN, shaped as an nn.Module so double_descent.fit() works.

One block = RY(x_i) encode -> RZ(t1), RY(t2) per qubit -> ring of CZ.
RZ comes before RY because RY(x)*RY(t) = RY(x+t): a trainable RY placed straight
after the encoding would be a data offset, not extra expressivity.
"""

import pennylane as qml
import torch
import torch.nn as nn

N_QUBITS = 10


def make_circuit(n_qubits):
    def circuit(inputs, weights):
        for block in weights:                      # weights: (B, n_qubits, 2)
            for w in range(n_qubits):              # re-upload the data every block
                qml.RY(inputs[..., w], wires=w)
            for w in range(n_qubits):
                qml.RZ(block[w, 0], wires=w)
                qml.RY(block[w, 1], wires=w)
            for w in range(n_qubits):
                qml.CZ(wires=[w, (w + 1) % n_qubits])
        return qml.expval(qml.PauliZ(0))           # local observable

    return circuit


class QNN(nn.Module):
    """n_blocks re-uploading blocks. 2 * n_qubits trainable params per block."""

    def __init__(self, n_blocks, n_qubits=N_QUBITS):
        super().__init__()
        device = qml.device("default.qubit", wires=n_qubits)
        self.qnode = qml.QNode(make_circuit(n_qubits), device,
                               interface="torch", diff_method="backprop")
        self.weights = nn.Parameter(
            2 * torch.pi * torch.rand(n_blocks, n_qubits, 2))

    def forward(self, x):
        z = self.qnode(x, self.weights)
        return torch.stack([z, -z], dim=-1)        # <Z> -> 2 logits
