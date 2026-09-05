"""Data loading, label noise, and angle rescaling.

Self-contained on purpose: the repo root is shared with a partner, so nothing here
imports from ../src. Hyperparameters are pinned to match src/double_descent.py.
"""

import json
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
RESULTS = ROOT / "results"


def load_pca():
    """Read the PCA-reduced CSVs written by ../src/reduce_dim.py."""
    def read(path):
        p = (ROOT / path).resolve()
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing — run ../src/generate_data.py then ../src/reduce_dim.py"
            )
        a = np.loadtxt(p, delimiter=",", skiprows=1)
        x, y = a[:, :-1].astype("float64"), a[:, -1].astype("int64")
        if not np.isfinite(x).all():
            raise ValueError(f"{p} contains non-finite features")
        if not np.array_equal(a[:, -1], y):
            raise ValueError(f"{p} contains non-integer labels")
        if ((y < 0) | (y >= CONFIG["n_classes"])).any():
            raise ValueError(f"{p} contains labels outside [0, {CONFIG['n_classes']})")
        return x, y

    x, y = read(CONFIG["train_csv"])
    x_test, y_test = read(CONFIG["test_csv"])
    if x.shape[1] != CONFIG["n_qubits"]:
        raise ValueError(f"{x.shape[1]} features but n_qubits={CONFIG['n_qubits']}")
    return {"x": x, "y": y, "x_test": x_test, "y_test": y_test}


def noisy_labels(y):
    """Corrupted training labels, generated once and cached to disk.

    Cached because both the QNN and the NN control must see byte-identical labels;
    regenerating would silently drift if any RNG call order ever changes.
    """
    RESULTS.mkdir(exist_ok=True)
    source_id = hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()[:16]
    cache = RESULTS / (f"labels_noisy_p{CONFIG['label_noise']}_"
                       f"s{CONFIG['noise_seed']}_{source_id}.npy")
    if cache.exists():
        out = np.load(cache)
        if len(out) != len(y):
            raise ValueError(f"{cache} has {len(out)} labels, data has {len(y)}")
        return out

    rng = np.random.default_rng(CONFIG["noise_seed"])
    out = y.copy()
    flip = rng.random(len(y)) < CONFIG["label_noise"]
    out[flip] = rng.integers(0, CONFIG["n_classes"], flip.sum())
    tmp = cache.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, out)
    tmp.replace(cache)
    print(f"wrote {cache.name}: {(out != y).mean():.1%} of labels actually changed")
    return out


class AngleScaler:
    """Per-component map into [-pi, pi]: standardize, clip at +/- clip_sigma, scale.

    Fit on train only. Standardizing alone is unbounded and RY is 2*pi-periodic, so
    values must be bounded or distinct inputs alias onto identical rotations.
    Equalizing every component to the same angular range is what stops the
    lowest-variance component becoming a near-dead qubit, at the cost of amplifying
    it relative to the first.
    """

    def __init__(self, clip_sigma=None):
        self.c = CONFIG["clip_sigma"] if clip_sigma is None else clip_sigma

    def fit(self, x):
        self.mean_ = x.mean(0)
        self.std_ = x.std(0)
        if (self.std_ <= 0).any():
            raise ValueError("zero-variance PCA component")
        return self

    def transform(self, x):
        z = (x - self.mean_) / self.std_
        clipped = (np.abs(z) > self.c).mean()
        return np.clip(z, -self.c, self.c) * (np.pi / self.c), clipped

    def fit_transform_pair(self, x_train, x_test):
        self.fit(x_train)
        a, f_tr = self.transform(x_train)
        b, f_te = self.transform(x_test)
        print(f"angles in [-pi, pi]; clipped {f_tr:.2%} of train, {f_te:.2%} of test")
        return a, b


def prepare(label_noise=True):
    """Angle-scaled inputs plus labels. Identical arrays feed the QNN and the NN."""
    d = load_pca()
    x, x_test = AngleScaler().fit_transform_pair(d["x"], d["x_test"])
    y = noisy_labels(d["y"]) if label_noise else d["y"]
    return {"x": x.astype("float32"), "y": y,
            "x_test": x_test.astype("float32"), "y_test": d["y_test"]}
