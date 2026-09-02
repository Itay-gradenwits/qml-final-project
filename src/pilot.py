"""Pilot: is a full QNN sweep affordable, and does it hit a barren plateau?

Run before committing a night to the real sweep.
"""

import time

import torch

import double_descent as dd
import qnn

BLOCKS = [1, 4, 16, 64]
N_INIT = 50


def build(n_blocks, input_size):
    return qnn.QNN(n_blocks, input_size)


def main():
    data = dd.add_label_noise(dd.load())
    dim = data["x"].shape[1]

    print("=== timing ===", flush=True)
    for b in BLOCKS:
        torch.manual_seed(0)
        model = build(b, dim)
        dd.fit(model, data, n_epoch=1)      # warm-up, discarded: first call pays
                                            # circuit construction + torch lazy init
        t0 = time.time(); dd.fit(model, data, n_epoch=1)
        t1 = time.time(); dd.fit(model, data, n_epoch=3)
        t2 = time.time()

        per_epoch = ((t2 - t1) - (t1 - t0)) / 2   # cancels eval overhead
        print(f"B={b:3d} params={20*b:5d} per-epoch {per_epoch:6.2f}s "
              f"-> 500 epochs {per_epoch * 500 / 3600:6.2f} h", flush=True)

    print("=== barren plateau ===", flush=True)
    for b in BLOCKS:
        v0, vm = dd.grad_stats(build, b, data, n_init=N_INIT)
        print(f"B={b:3d} grad_var_0 {v0:.3e}  grad_var_mean {vm:.3e}", flush=True)


if __name__ == "__main__":
    main()
