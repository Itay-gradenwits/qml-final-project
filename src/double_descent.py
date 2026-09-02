"""Double descent on MNIST-1D, following notebooks/deep-double-descent.ipynb."""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
TRAIN_CSV = ROOT / "data" / "mnist1d-40-03-pca10s-train.csv"
TEST_CSV = ROOT / "data" / "mnist1d-40-03-pca10s-test.csv"
N_CLASSES = 2
HIDDEN_SIZES = np.unique(np.concatenate([
    np.geomspace(2, 300, 20, dtype=int),      # original grid, keeps comparability
    np.geomspace(400, 1500, 5, dtype=int),    # extended tail
]))
LABEL_NOISE = 0.27  # random relabel; with K classes only (K-1)/K of these flip
N_EPOCH = 500
SEED = 42  # seeds model init + batch order, so a sweep is reproducible


def load(train_csv=TRAIN_CSV, test_csv=TEST_CSV):
    def read(path):
        a = np.loadtxt(path, delimiter=",", skiprows=1)
        return a[:, :-1].astype("float32"), a[:, -1].astype("long")

    (x, y), (x_test, y_test) = read(train_csv), read(test_csv)
    return {"x": x, "y": y, "x_test": x_test, "y_test": y_test}


def add_label_noise(data, p=LABEL_NOISE, seed=0):
    """Replace p of the *training* labels with a uniform random class."""
    rng = np.random.default_rng(seed)
    y = data["y"].copy()
    flip = rng.random(len(y)) < p
    y[flip] = rng.integers(0, N_CLASSES, flip.sum())
    return {**data, "y": y}


def get_model(n_hidden, input_size):
    return nn.Sequential(
        nn.Linear(input_size, n_hidden), nn.ReLU(),
        nn.Linear(n_hidden, n_hidden), nn.ReLU(),
        nn.Linear(n_hidden, N_CLASSES),
    )


def fit(model, data, n_epoch=N_EPOCH):
    """Train to convergence, then report train/test error (%)."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    x, y = torch.tensor(data["x"]), torch.tensor(data["y"])
    x_test, y_test = torch.tensor(data["x_test"]), torch.tensor(data["y_test"])
    loader = DataLoader(TensorDataset(x, y), batch_size=100, shuffle=True)

    for _ in range(n_epoch):
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss_fn(model(x_batch), y_batch).backward()
            optimizer.step()

    with torch.no_grad():
        err = lambda xx, yy: 100 * (model(xx).argmax(1) != yy).float().mean().item()
        return err(x, y), err(x_test, y_test), loss_fn(model(x), y).item()


def grad_stats(build_model, size, data, n_init=100, batch=100):
    """Gradient variance over random inits, WITHOUT training.

    A barren plateau is a property of the landscape, not the trajectory: if the
    gradient at a random point is ~0, the optimizer never moves. Mean is ~0 by
    symmetry, so variance is what measures typical magnitude. Exponential decay
    of this in `size` means results past that point are an optimization failure,
    not a capacity result.
    """
    x, y = torch.tensor(data["x"][:batch]), torch.tensor(data["y"][:batch])
    loss_fn = nn.CrossEntropyLoss()

    grads = []
    for i in range(n_init):
        torch.manual_seed(10_000 + i)
        model = build_model(size, data["x"].shape[1])
        loss_fn(model(x), y).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))

    g = torch.stack(grads)
    return g[:, 0].var().item(), g.var(0).mean().item()


def mean_abs_grad(model, data, batch=100):
    """Mean |gradient| after training: distinguishes 'still learning' from 'stuck'."""
    model.zero_grad()
    x, y = torch.tensor(data["x"][:batch]), torch.tensor(data["y"][:batch])
    nn.CrossEntropyLoss()(model(x), y).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()]).abs().mean().item()


def run_sweep(label_noise=True, build_model=get_model, sizes=HIDDEN_SIZES,
              tag="nn", log_grads=False):
    """Sweep model sizes, recording train/test error to a CSV."""
    data = load()
    if label_noise:
        data = add_label_noise(data)

    name = f"double_descent_{tag}_{'noisy' if label_noise else 'clean'}.csv"
    out = ROOT / "results" / name
    out.parent.mkdir(exist_ok=True)

    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["hidden_size", "n_params", "train_err", "test_err",
                         "train_loss", "grad_var_0", "grad_var_mean",
                         "final_grad"])

        for h in sizes:
            gv0, gvm = grad_stats(build_model, int(h), data) if log_grads else ("", "")

            torch.manual_seed(SEED + int(h))
            model = build_model(int(h), data["x"].shape[1])
            train_err, test_err, train_loss = fit(model, data)
            n_params = sum(p.numel() for p in model.parameters())
            fg = mean_abs_grad(model, data)

            writer.writerow([h, n_params, f"{train_err:.2f}", f"{test_err:.2f}",
                             f"{train_loss:.6f}",
                             f"{gv0:.3e}" if log_grads else "",
                             f"{gvm:.3e}" if log_grads else "",
                             f"{fg:.3e}"])
            f.flush()  # written after every model, so a crash keeps the results
            print(f"h={h:4d} params={n_params:6d} train={train_err:5.2f} "
                  f"test={test_err:5.2f} loss={train_loss:.2e} "
                  f"gvar={gv0:.2e} fgrad={fg:.2e}" if log_grads else
                  f"h={h:4d} params={n_params:6d} train={train_err:5.2f} "
                  f"test={test_err:5.2f} loss={train_loss:.2e} fgrad={fg:.2e}")
    return out


if __name__ == "__main__":
    run_sweep(label_noise=False)
