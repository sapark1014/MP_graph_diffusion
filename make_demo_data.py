"""Demo data: 2, 3 and 4 Gaussian classes in 2-D, centers equally spaced on a circle of radius 1.5,
s.d. 1.1, with 40 reference points per class and 10 unlabeled points per class to classify."""
import os

import numpy as np
import pandas as pd


def make_demo(n_classes, n_ref=40, n_new=10, radius=1.5, sd=1.1, seed=7):
    rng = np.random.default_rng(seed)
    angles = np.pi / 2 + 2 * np.pi * np.arange(n_classes) / n_classes
    centers = radius * np.c_[np.cos(angles), np.sin(angles)]
    names = [f"class{k + 1}" for k in range(n_classes)]
    ref = [centers[k] + sd * rng.standard_normal((n_ref, 2)) for k in range(n_classes)]
    new = [centers[k] + sd * rng.standard_normal((n_new, 2)) for k in range(n_classes)]
    X = np.vstack(ref + new)
    labels = np.repeat(names, n_ref).tolist() + [""] * (n_new * n_classes)
    return pd.DataFrame({"label": labels, "x1": X[:, 0].round(6), "x2": X[:, 1].round(6)})


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for c in (2, 3, 4):
        path = os.path.join("data", f"demo_{c}_classes.csv")
        make_demo(c).to_csv(path, index=False)
        print("saved", path)
