"""Capacity sweep for the QNN and the matched NN control.

Usage:
  python sweep.py --model qnn --noisy          # main run
  python sweep.py --model qnn --clean          # control: label noise is the claim
  python sweep.py --model nn  --noisy
  python sweep.py --model qnn --noisy --pilot  # 4 points, for timing and gradients
  python sweep.py --model qnn --probe          # landscape probe only, no training

Pre-registered interpolation criterion, fixed before any results are seen:
the threshold is the smallest capacity whose train error is exactly 0.00.
"""

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import data as D
from gradients import (assert_no_dead_parameters, grad_norm, landscape_probe,
                       write_probe_csv)
from qnn import QNN, make_nn, n_params

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CFG = D.CONFIG


def peak_mem_mb():
    """macOS reports ru_maxrss in bytes; Linux in kilobytes."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    import sys
    return rss / 1e6 if sys.platform == "darwin" else rss / 1e3


def build(model_name, size, input_size):
    if model_name == "qnn":
        return QNN(CFG["n_qubits"], int(size), beta_init=CFG["beta_init"],
                   dtype=CFG["dtype"], use_checkpoint=CFG["checkpoint_blocks"])
    return make_nn(int(size), input_size, CFG["n_classes"])


def make_optimizer(model_name, model):
    if model_name == "qnn":
        return torch.optim.Adam(model.parameters(), lr=CFG["qnn_lr"])
    return torch.optim.SGD(model.parameters(), lr=CFG["nn_lr"],
                           momentum=CFG["nn_momentum"])


@torch.no_grad()
def error_pct(model, x, y, chunk=2000):
    """0/1 error in percent, evaluated in chunks so the test set fits in memory."""
    model.eval()
    wrong = 0
    for i in range(0, len(x), chunk):
        pred = model(x[i:i + chunk]).argmax(1)
        wrong += int((pred != y[i:i + chunk]).sum())
    model.train()
    return 100.0 * wrong / len(x)


@torch.no_grad()
def mean_loss(model, x, y, chunk=2000):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total = sum(float(loss_fn(model(x[i:i + chunk]), y[i:i + chunk]))
                for i in range(0, len(x), chunk))
    model.train()
    return total / len(x)


def fit(model, model_name, d, trace_path=None):
    """Train for a fixed epoch budget, tracing loss and gradient norm as we go."""
    loss_fn = nn.CrossEntropyLoss()
    opt = make_optimizer(model_name, model)

    x, y = torch.tensor(d["x"]), torch.tensor(d["y"])
    x_test, y_test = torch.tensor(d["x_test"]), torch.tensor(d["y_test"])
    loader = DataLoader(TensorDataset(x, y), batch_size=CFG["batch_size"], shuffle=True)

    trace, every = [], CFG["grad_trace_every"]
    model.train()
    for epoch in range(CFG["n_epoch"]):
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss_fn(model(xb), yb).backward()
            opt.step()
        if every and (epoch % every == 0 or epoch == CFG["n_epoch"] - 1):
            gn, lo = grad_norm(model, x[:CFG["batch_size"]], y[:CFG["batch_size"]])
            trace.append((epoch, lo, gn))

    if trace_path:
        with open(trace_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "batch_loss", "grad_norm"])
            w.writerows([[e, f"{l:.6e}", f"{g:.6e}"] for e, l, g in trace])

    final_gn, _ = grad_norm(model, x[:CFG["batch_size"]], y[:CFG["batch_size"]])
    beta = float(model.beta) if hasattr(model, "beta") else float("nan")
    return {
        "train_err": error_pct(model, x, y),
        "test_err": error_pct(model, x_test, y_test),
        "train_loss": mean_loss(model, x, y),
        "final_grad_norm": final_gn,
        "beta": beta,   # if this runs away, low train loss is cheap confidence, not capacity
    }


def run_sweep(model_name, label_noise, pilot=False):
    d = D.prepare(label_noise=label_noise)
    key = "pilot_blocks" if pilot else ("blocks" if model_name == "qnn" else "hidden_sizes")
    sizes = CFG[key]
    tag = f"{model_name}_{'noisy' if label_noise else 'clean'}{'_pilot' if pilot else ''}"

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"sweep_{tag}.csv"
    (RESULTS / "traces").mkdir(exist_ok=True)

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["size", "n_params", "seed", "train_err", "test_err", "train_loss",
                    "final_grad_norm", "beta", "interpolates", "wall_s", "peak_mem_mb"])
        for size in sizes:
            for seed in CFG["seeds"]:
                torch.manual_seed(seed * 10_000 + int(size))
                model = build(model_name, size, d["x"].shape[1])
                t0 = time.time()
                r = fit(model, model_name, d,
                        trace_path=RESULTS / "traces" / f"{tag}_s{size}_seed{seed}.csv")
                wall = time.time() - t0
                row = [size, n_params(model), seed, f"{r['train_err']:.2f}",
                       f"{r['test_err']:.2f}", f"{r['train_loss']:.6e}",
                       f"{r['final_grad_norm']:.6e}", f"{r['beta']:.4f}",
                       int(r["train_err"] == 0.0), f"{wall:.1f}",
                       f"{peak_mem_mb():.0f}"]
                w.writerow(row)
                f.flush()   # a crash keeps everything already computed
                print(f"{model_name} size={size:<4} seed={seed} "
                      f"params={n_params(model):<6} train={r['train_err']:5.2f} "
                      f"test={r['test_err']:5.2f} loss={r['train_loss']:.2e} "
                      f"|g|={r['final_grad_norm']:.2e} beta={r['beta']:.2f} {wall:.0f}s")
    print("wrote", out)
    return out


def run_probe(pilot=True):
    """Barren-plateau landscape probe. No training: this measures the surface."""
    d = D.prepare(label_noise=True)
    ns = CFG["grad_probe_samples"]
    x, y = torch.tensor(d["x"][:ns]).double(), torch.tensor(d["y"][:ns])

    rows = []
    for b in CFG["pilot_blocks"] if pilot else CFG["blocks"]:
        p = landscape_probe(CFG["n_qubits"], int(b), x, y,
                            n_inits=CFG["grad_probe_inits"],
                            dtype=CFG["grad_probe_dtype"],
                            beta_init=CFG["beta_init"])
        assert_no_dead_parameters(p)
        rows.append(p)
        print(f"B={b:<4} var_mean={p['var_mean']:.3e} var_k={p['var_single_k']:.3e} "
              f"median|g|={p['abs_grad_median']:.3e} dead={p['n_dead']}")

    RESULTS.mkdir(exist_ok=True)
    path = write_probe_csv(RESULTS / "grad_probe_qnn.csv", rows)
    print("wrote", path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qnn", "nn"], default="qnn")
    ap.add_argument("--clean", action="store_true", help="no label noise (the control)")
    ap.add_argument("--noisy", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--probe", action="store_true", help="landscape probe only")
    a = ap.parse_args()

    if a.probe:
        run_probe(pilot=not a.noisy)
    else:
        run_sweep(a.model, label_noise=not a.clean, pilot=a.pilot)
