import json
from pathlib import Path

import numpy as np
from mnist1d.data import make_dataset, get_dataset_args, get_templates


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "data_config.json"
REQUIRED_KEYS = ("num_examples", "seq_length", "train_split", "seed", "classes")


def load_config(path=CONFIG_PATH):
    """Read and validate the JSON config."""
    config = json.loads(path.read_text())

    missing = [k for k in REQUIRED_KEYS if k not in config]
    if missing:
        raise ValueError(f"{path}: missing key(s) {missing}")
    unknown = [k for k in config if k not in REQUIRED_KEYS]
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}")
    if not 0 < config["train_split"] < 1:
        raise ValueError(f"{path}: train_split must be in (0, 1)")
    classes = config["classes"]
    if len(set(classes)) < 2 or not set(classes) <= set(range(10)):
        raise ValueError(f"{path}: classes must be 2+ distinct digits from 0-9")
    if config["num_examples"] < len(classes):
        raise ValueError(f"{path}: num_examples must be at least one per class")

    return config


def build_template(classes):
    """Keep only the requested digits, relabelled 0..K-1."""
    templates = get_templates()
    idx = [int(np.where(templates["y"] == c)[0][0]) for c in classes]
    return {"x": templates["x"][idx], "t": templates["t"],
            "y": np.arange(len(classes))}


def build_args(config):
    args = get_dataset_args()
    args.num_samples = config["num_examples"]
    args.final_seq_length = config["seq_length"]
    args.train_split = config["train_split"]
    args.seed = config["seed"]
    return args


def generate(config):
    args = build_args(config)
    data = make_dataset(args, template=build_template(config["classes"]))

    return data['x'], data['x_test'], data['y'], data['y_test']


def write_csv(path, x, y):
    header = ",".join(f"f{i:02d}" for i in range(x.shape[1])) + ",label"
    np.savetxt(path, np.column_stack([x, y]), delimiter=",", header=header,
               comments="", fmt=["%.6f"] * x.shape[1] + ["%d"])


def main():
    config = load_config()
    x, x_test, y, y_test = generate(config)
    
    data_dir = PROJECT_ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    tag = f"{x.shape[1]}-{''.join(str(c) for c in config['classes'])}"

    write_csv(data_dir / f"mnist1d-{tag}-raw-train.csv", x, y)
    write_csv(data_dir / f"mnist1d-{tag}-raw-test.csv", x_test, y_test)

if __name__ == "__main__":
    main()
