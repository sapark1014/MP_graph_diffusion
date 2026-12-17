"""Synthetic example: three Gaussian classes in 2-D, centers equally spaced on a circle of radius 1.5,
s.d. 1.1, with 40 reference points per class and 10 unlabeled points per class to classify."""
import os

import numpy as np
import pandas as pd


def make_synthetic(n_classes=3, n_ref=40, n_new=10, radius=1.5, sd=1.1, seed=7):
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
    make_synthetic().to_csv(os.path.join("data", "synthetic_example.csv"), index=False)
    print("saved data/synthetic_example.csv")
