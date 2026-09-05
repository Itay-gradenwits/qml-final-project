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
import hashlib
import json
import os
import platform
import sys
import threading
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
CSV_HEADER = ["size", "n_params", "seed", "epochs", "train_err", "test_err",
              "train_loss", "final_grad_norm", "beta", "interpolates", "wall_s",
              "train_wall_s", "estimated_full_wall_s", "peak_mem_mb"]


class PeakMemoryMonitor:
    """Sample this process's resident memory so each sweep point has its own peak."""

    def __init__(self, interval_s=0.05):
        try:
            import psutil
        except ImportError as e:
            raise RuntimeError("psutil is required for reliable per-run memory data") from e
        self.process = psutil.Process()
        self.interval_s = interval_s
        self.stop = threading.Event()
        self.peak_mb = 0.0

    def _sample(self):
        self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / 1e6)

    def _run(self):
        while not self.stop.wait(self.interval_s):
            self._sample()

    def __enter__(self):
        self._sample()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self._sample()
        self.stop.set()
        self.thread.join()


def build(model_name, size, input_size):
    if model_name == "qnn":
        use_checkpoint = (CFG["checkpoint_blocks"] and
                          int(size) >= CFG.get("checkpoint_min_blocks", 1))
        return QNN(CFG["n_qubits"], int(size), beta_init=CFG["beta_init"],
                   dtype=CFG["dtype"], use_checkpoint=use_checkpoint)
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


def fit(model, model_name, d, trace_path=None, shuffle_seed=0, n_epoch=None):
    """Train for a fixed epoch budget, tracing loss and gradient norm as we go."""
    loss_fn = nn.CrossEntropyLoss()
    opt = make_optimizer(model_name, model)

    x, y = torch.tensor(d["x"]), torch.tensor(d["y"])
    x_test, y_test = torch.tensor(d["x_test"]), torch.tensor(d["y_test"])
    generator = torch.Generator().manual_seed(shuffle_seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=CFG["batch_size"],
                        shuffle=True, generator=generator)

    n_epoch = CFG["n_epoch"] if n_epoch is None else n_epoch
    trace, every = [], CFG["grad_trace_every"]
    model.train()
    train_t0 = time.perf_counter()
    for epoch in range(n_epoch):
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss_fn(model(xb), yb).backward()
            opt.step()
        if every and (epoch % every == 0 or epoch == n_epoch - 1):
            gn, lo = grad_norm(model, x[:CFG["batch_size"]], y[:CFG["batch_size"]])
            trace.append((epoch, lo, gn))
    train_wall_s = time.perf_counter() - train_t0

    if trace_path:
        with open(trace_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "batch_loss", "grad_norm"])
            w.writerows([[e, f"{l:.6e}", f"{g:.6e}"] for e, l, g in trace])

    final_gn, _ = grad_norm(model, x[:CFG["batch_size"]], y[:CFG["batch_size"]])
    beta = float(model.beta.detach()) if hasattr(model, "beta") else float("nan")
    return {
        "train_err": error_pct(model, x, y),
        "test_err": error_pct(model, x_test, y_test),
        "train_loss": mean_loss(model, x, y),
        "final_grad_norm": final_gn,
        "beta": beta,   # if this runs away, low train loss is cheap confidence, not capacity
        "train_wall_s": train_wall_s,
    }


def _data_fingerprint(d):
    h = hashlib.sha256()
    for name in ("x", "y", "x_test", "y_test"):
        a = np.ascontiguousarray(d[name])
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _metadata(model_name, label_noise, pilot, d):
    code = hashlib.sha256()
    for name in ("qnn.py", "sweep.py", "data.py", "gradients.py"):
        code.update(name.encode())
        code.update((ROOT / name).read_bytes())
    return {
        "schema": 1,
        "model": model_name,
        "label_noise": label_noise,
        "pilot": pilot,
        "config": CFG,
        "data_sha256": _data_fingerprint(d),
        "code_sha256": code.hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def _open_resumable_csv(path, metadata):
    meta_path = path.with_suffix(".meta.json")
    completed = set()
    if path.exists() or meta_path.exists():
        if not (path.exists() and meta_path.exists()):
            raise RuntimeError(f"incomplete result pair: {path} / {meta_path}")
        old_meta = json.loads(meta_path.read_text())
        if old_meta != metadata:
            raise RuntimeError(f"refusing to mix results from a different run in {path}")
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != CSV_HEADER:
                raise RuntimeError(f"unexpected columns in {path}: {reader.fieldnames}")
            for row in reader:
                completed.add((int(row["size"]), int(row["seed"])))
        f = open(path, "a", newline="")
        return f, csv.writer(f), completed

    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    tmp.replace(meta_path)
    f = open(path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(CSV_HEADER)
    f.flush()
    os.fsync(f.fileno())
    return f, writer, completed


def run_sweep(model_name, label_noise, pilot=False):
    d = D.prepare(label_noise=label_noise)
    key = "pilot_blocks" if pilot else ("blocks" if model_name == "qnn" else "hidden_sizes")
    sizes = CFG[key]
    epochs = CFG["pilot_n_epoch"] if pilot else CFG["n_epoch"]
    tag = f"{model_name}_{'noisy' if label_noise else 'clean'}{'_pilot' if pilot else ''}"

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"sweep_{tag}.csv"
    (RESULTS / "traces").mkdir(exist_ok=True)

    f, w, completed = _open_resumable_csv(
        out, _metadata(model_name, label_noise, pilot, d))
    with f:
        for size in sizes:
            for seed in CFG["seeds"]:
                key = (int(size), int(seed))
                if key in completed:
                    print(f"resume: skipping completed size={size} seed={seed}")
                    continue
                run_seed = seed * 10_000 + int(size)
                torch.manual_seed(run_seed)
                model = build(model_name, size, d["x"].shape[1])
                t0 = time.perf_counter()
                with PeakMemoryMonitor() as memory:
                    r = fit(model, model_name, d,
                            trace_path=RESULTS / "traces" / f"{tag}_s{size}_seed{seed}.csv",
                            shuffle_seed=run_seed, n_epoch=epochs)
                wall = time.perf_counter() - t0
                fixed_wall = wall - r["train_wall_s"]
                estimated_full = (r["train_wall_s"] * CFG["n_epoch"] / epochs
                                  + fixed_wall)
                row = [size, n_params(model), seed, epochs, f"{r['train_err']:.2f}",
                       f"{r['test_err']:.2f}", f"{r['train_loss']:.6e}",
                       f"{r['final_grad_norm']:.6e}", f"{r['beta']:.4f}",
                       int(r["train_err"] == 0.0), f"{wall:.1f}",
                       f"{r['train_wall_s']:.1f}", f"{estimated_full:.1f}",
                       f"{memory.peak_mb:.0f}"]
                w.writerow(row)
                f.flush()
                os.fsync(f.fileno())  # a crash keeps every completed row on disk
                print(f"{model_name} size={size:<4} seed={seed} "
                      f"params={n_params(model):<6} train={r['train_err']:5.2f} "
                      f"test={r['test_err']:5.2f} loss={r['train_loss']:.2e} "
                      f"|g|={r['final_grad_norm']:.2e} beta={r['beta']:.2f} "
                      f"{wall:.0f}s (full est. {estimated_full:.0f}s)")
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
    noise = ap.add_mutually_exclusive_group()
    noise.add_argument("--clean", action="store_true",
                       help="no label noise (the control)")
    noise.add_argument("--noisy", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--probe", action="store_true", help="landscape probe only")
    a = ap.parse_args()

    if a.probe:
        run_probe(pilot=not a.noisy)
    else:
        run_sweep(a.model, label_noise=not a.clean, pilot=a.pilot)
