"""Double-descent verdict plot.

Three panels: the capacity sweep with the noisy/clean pair, the barren-plateau probe,
and the convergence evidence. The verdict is computed, printed, and written onto the
figure so the answer is not left to eyeballing.

Usage:  python plot.py [--model qnn]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def read_sweep(path):
    """Aggregate over seeds -> per-size mean and spread."""
    if not path.exists():
        return None
    by = defaultdict(list)
    for r in csv.DictReader(open(path)):
        by[int(r["size"])].append(r)
    sizes = sorted(by)
    g = lambda s, k: np.array([float(r[k]) for r in by[s]])
    return {
        "size": np.array(sizes),
        "params": np.array([int(by[s][0]["n_params"]) for s in sizes]),
        "test": np.array([g(s, "test_err").mean() for s in sizes]),
        "test_sd": np.array([g(s, "test_err").std() for s in sizes]),
        "train": np.array([g(s, "train_err").mean() for s in sizes]),
        "loss": np.array([g(s, "train_loss").mean() for s in sizes]),
        "gnorm": np.array([g(s, "final_grad_norm").mean() for s in sizes]),
        "interp": np.array([g(s, "interpolates").min() for s in sizes]),
        "n_seeds": len(by[sizes[0]]),
    }


def verdict(s, noise):
    """Locate the first minimum, the peak, and the recovery. Fixed rules, no tuning."""
    t = s["test"]
    if len(t) < 4:
        return {"call": "too few points", "detail": f"{len(t)} sizes"}

    i_peak = 1 + int(np.argmax(t[1:-1]))
    i_min1 = int(np.argmin(t[:i_peak + 1]))
    i_end = i_peak + int(np.argmin(t[i_peak:]))
    rise, recov = t[i_peak] - t[i_min1], t[i_peak] - t[i_end]

    if rise < 2 * noise:
        call = "no peak — rise is within seed noise"
    elif recov < 0.5 * rise:
        call = "peak but no second descent"
    else:
        call = "double descent"

    thr = s["size"][s["interp"] > 0]
    return {"call": call, "rise": rise, "recovery": recov,
            "i_min1": i_min1, "i_peak": i_peak, "i_end": i_end,
            "noise": noise, "rise_in_noise": rise / noise if noise else float("inf"),
            "threshold": int(thr[0]) if len(thr) else None,
            "detail": (f"min {t[i_min1]:.2f} @ {s['size'][i_min1]} -> "
                       f"peak {t[i_peak]:.2f} @ {s['size'][i_peak]} -> "
                       f"{t[i_end]:.2f} @ {s['size'][i_end]}  "
                       f"(rise {rise:+.2f} = {rise / noise:.1f} sigma)" if noise
                       else "")}


def read_probe(path):
    if not path.exists():
        return None
    by = {}
    for r in csv.DictReader(open(path)):
        by[int(r["n_blocks"])] = float(r["var_mean_circuit"])
    b = sorted(by)
    return np.array(b), np.array([by[k] for k in b])


def plot(model="qnn"):
    noisy = read_sweep(RESULTS / f"sweep_{model}_noisy.csv")
    clean = read_sweep(RESULTS / f"sweep_{model}_clean.csv")
    if noisy is None:
        raise SystemExit(f"no results/sweep_{model}_noisy.csv — run sweep.py first")

    noise = float(np.mean(noisy["test_sd"])) or 0.5
    v = verdict(noisy, noise)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))

    a = ax[0]
    a.plot(noisy["params"], noisy["test"], "o-", color="#D85A30", label="noisy — test")
    a.fill_between(noisy["params"], noisy["test"] - noisy["test_sd"],
                   noisy["test"] + noisy["test_sd"], color="#D85A30", alpha=0.18)
    a.plot(noisy["params"], noisy["train"], "--", color="#D85A30", alpha=0.45,
           label="noisy — train")
    if clean is not None:
        a.plot(clean["params"], clean["test"], "s-", color="#1D9E75", label="clean — test")
        a.plot(clean["params"], clean["train"], "--", color="#1D9E75", alpha=0.45,
               label="clean — train")
    for i, lab in [(v["i_min1"], "1st min"), (v["i_peak"], "peak"), (v["i_end"], "end")]:
        a.annotate(lab, (noisy["params"][i], noisy["test"][i]),
                   textcoords="offset points", xytext=(0, 10), fontsize=8, ha="center")
    if v["threshold"] is not None:
        p = noisy["params"][noisy["size"] == v["threshold"]][0]
        a.axvline(p, color="#888780", ls=":", lw=1.2)
        a.annotate("train err = 0", (p, a.get_ylim()[1]), rotation=90, fontsize=8,
                   va="top", ha="right", color="#5F5E5A")
    a.set_xscale("log")
    a.set_xlabel("live parameters")
    a.set_ylabel("error (%)")
    a.set_title(f"capacity sweep — {v['call']}", fontsize=10)
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    a = ax[1]
    pr = read_probe(RESULTS / f"grad_probe_{model}.csv")
    if pr is None:
        a.text(0.5, 0.5, "no grad_probe_qnn.csv\nrun: python sweep.py --probe",
               ha="center", va="center", fontsize=9, transform=a.transAxes)
    else:
        a.plot(pr[0], pr[1], "o-", color="#534AB7")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("blocks B")
        a.set_ylabel("Var[dC/dtheta] over random inits")
        a.grid(alpha=0.3, which="both")
    a.set_title("barren-plateau probe — straight line down = plateau", fontsize=10)

    a = ax[2]
    a.plot(noisy["params"], np.maximum(noisy["loss"], 1e-12), "o-", color="#378ADD",
           label="train loss")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("live parameters")
    a.set_ylabel("train loss")
    a2 = a.twinx()
    a2.plot(noisy["params"], np.maximum(noisy["gnorm"], 1e-12), "^--", color="#BA7517",
            alpha=0.8, label="final |grad|")
    a2.set_yscale("log")
    a2.set_ylabel("final gradient norm")
    a.grid(alpha=0.3)
    a.set_title("convergence — is the peak inside the converged region?", fontsize=10)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")

    fig.suptitle(f"{model.upper()}: {v['call']}   |   {v['detail']}   |   "
                 f"{noisy['n_seeds']} seed(s), sigma={noise:.2f}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS / f"double_descent_{model}.png"
    fig.savefig(out, dpi=150)

    print(f"\nVERDICT: {v['call']}")
    print(f"  {v['detail']}")
    print(f"  recovery {v['recovery']:+.2f} of a {v['rise']:+.2f} rise")
    print(f"  interpolation threshold (train err = 0): {v['threshold']}")
    print(f"  seed noise sigma = {noise:.2f} over {noisy['n_seeds']} seed(s)")
    if noisy["n_seeds"] < 3:
        print("  WARNING: fewer than 3 seeds — sigma is not a usable error bar")
    print("saved", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qnn")
    plot(ap.parse_args().model)
