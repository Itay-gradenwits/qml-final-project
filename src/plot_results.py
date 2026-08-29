"""Plot error vs hidden layer size."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = [
    "results/double_descent_nn_noisy.csv",
    "results/double_descent_nn_clean.csv",
]


def read(path):
    rows = list(csv.DictReader(open(path)))
    return ([int(r["hidden_size"]) for r in rows],
            [float(r["train_err"]) for r in rows],
            [float(r["test_err"]) for r in rows])


def plot(paths=RESULTS):
    fig, ax = plt.subplots(figsize=(8, 5))

    for path in paths:
        h, train, test = read(path)
        name = Path(path).stem
        line, = ax.plot(h, test, "o-", label=f"{name} — test")
        ax.plot(h, train, "--", color=line.get_color(), alpha=0.4,
                label=f"{name} — train")

    ax.set_xscale("log")
    ax.set_xlabel("hidden layer size")
    ax.set_ylabel("error (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = Path("results") / ("_vs_".join(Path(p).stem for p in paths) + ".png")
    fig.savefig(out, dpi=150)
    print("saved", out)
    return out


if __name__ == "__main__":
    plot()
