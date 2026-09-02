"""Reduce feature dimension with PCA, fit on the training set only."""

import json
from pathlib import Path

import numpy as np
from generate_data import write_csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "pca_config.json"


def read_csv(path):
    a = np.loadtxt(PROJECT_ROOT / path, delimiter=",", skiprows=1)
    return a[:, :-1], a[:, -1].astype(int)


def pca(x_train, x_test, n_components):
    """Fit on x_train, apply to both. Returns projections and variance kept."""
    mean = x_train.mean(0)
    _, s, vt = np.linalg.svd(x_train - mean, full_matrices=False)

    components = vt[:n_components]
    kept = (s[:n_components] ** 2).sum() / (s ** 2).sum()
    return (x_train - mean) @ components.T, (x_test - mean) @ components.T, kept


def scale_to_pi(x_train, x_test):
    """Per-component scale into [-pi, pi]. Fit on train; test is clipped.

    RY is 2*pi-periodic, so any |angle| > pi aliases onto a different rotation.
    Scaling per component (not globally) also stops the low-variance components
    from becoming near-zero rotations on their qubits.
    """
    scale = np.abs(x_train).max(0)
    clipped = (np.abs(x_test / scale) > 1).mean()
    return (x_train / scale) * np.pi, np.clip(x_test / scale, -1, 1) * np.pi, clipped


def main():
    config = json.loads(CONFIG_PATH.read_text())

    x_train, y_train = read_csv(config["train_in"])
    x_test, y_test = read_csv(config["test_in"])

    x_train_p, x_test_p, kept = pca(x_train, x_test, config["n_components"])
    x_train_p, x_test_p, clipped = scale_to_pi(x_train_p, x_test_p)

    write_csv(PROJECT_ROOT / config["train_out"], x_train_p, y_train)
    write_csv(PROJECT_ROOT / config["test_out"], x_test_p, y_test)

    print(f"{x_train.shape[1]} -> {config['n_components']} dims, "
          f"{kept:.1%} of variance kept")
    print(f"scaled to [-pi, pi]; {clipped:.3%} of test values clipped")
    print(f"wrote {config['train_out']}  {x_train_p.shape}")
    print(f"wrote {config['test_out']}   {x_test_p.shape}")


if __name__ == "__main__":
    main()
