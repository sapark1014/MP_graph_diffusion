import argparse
import os

# One BLAS thread per process: faster for the many small eigendecompositions of the selection.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from functions.graph_diffusion import class_probabilities
from functions.parameter_selection import NU0_GRID, select_parameters


def load_features(path, label_col):
    df = pd.read_csv(path)
    labels = df[label_col].astype("string").str.strip()
    is_ref = labels.notna() & (labels != "")
    X = df.drop(columns=[label_col]).select_dtypes("number").to_numpy(dtype=float)
    span = X.max(0) - X.min(0)
    X = (X - X.min(0)) / np.where(span > 0, span, 1.0)
    return df, labels, is_ref.to_numpy(), X


def main():
    ap = argparse.ArgumentParser(description="Graph diffusion classification with two-stage parameter selection.")
    ap.add_argument("input", help="CSV file: one row per data point, a label column and numeric feature columns")
    ap.add_argument("--label_col", default="label", help="column with the class of each reference point "
                                                          "(empty for the points to classify)")
    ap.add_argument("--output_dir", default="results")
    ap.add_argument("--K", type=float, help="use this K instead of selecting it (requires --nu0)")
    ap.add_argument("--nu0", type=float, help="use this nu0 instead of selecting it (requires --K)")
    ap.add_argument("--tau", type=float, default=0.5, help="threshold for leaning toward a class")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for the parameter selection")
    args = ap.parse_args()
    if (args.K is None) != (args.nu0 is None):
        ap.error("give both --K and --nu0, or neither")

    df, labels, is_ref, X = load_features(args.input, args.label_col)
    classes = sorted(labels[is_ref].unique())
    order = np.r_[np.flatnonzero(is_ref), np.flatnonzero(~is_ref)]
    X = X[order]
    y = np.array([classes.index(c) for c in labels[is_ref]])
    n = len(y)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{n} reference points ({', '.join(f'{c}: {(y == k).sum()}' for k, c in enumerate(classes))}), "
          f"{len(X) - n} points to classify, {X.shape[1]} features")

    if args.K is not None and args.nu0 is not None:
        K, nu0 = args.K, args.nu0
    else:
        sel = select_parameters(D[:n, :n], y, nu0s=NU0_GRID, workers=args.workers)
        K, nu0 = sel["K"], sel["nu0"]
        Kg, Ng = np.meshgrid(sel["Ks"], sel["nu0s"], indexing="ij")
        pd.DataFrame({"K": Kg.ravel(), "nu0": Ng.ravel(), "F": sel["F"].ravel(), "T": sel["T"].ravel(),
                      "J1": sel["J1"].ravel()}).to_csv(os.path.join(args.output_dir, "selection_grid.csv"),
                                                       index=False)
        rows = np.arange(len(sel["Ks"]))
        j = np.searchsorted(sel["nu0s"], sel["nu0_path"])
        pd.DataFrame({"K": sel["Ks"], "nu0_star": sel["nu0_path"], "F": sel["F"][rows, j],
                      "T": sel["T"][rows, j], "F_hat": sel["F_hat"], "T_hat": sel["T_hat"],
                      "J2": sel["J2"]}).to_csv(os.path.join(args.output_dir, "selection_path.csv"), index=False)
        print(f"K range {sel['Ks'][0]:g}-{sel['Ks'][-1]:g}, nu0 range {NU0_GRID[0]:g}-{NU0_GRID[-1]:g}")
    print(f"K = {K:g}, nu0 = {nu0:g}")

    phi = np.empty((len(X), len(classes)))
    phi[order] = class_probabilities(D, y, K, nu0, len(classes))
    out = pd.DataFrame({"row": np.arange(len(df)), args.label_col: labels.fillna("")})
    for k, c in enumerate(classes):
        out[f"phi_{c}"] = phi[:, k]
    group = np.where(phi.max(1) >= args.tau, [f"{c}-leaning" for c in np.array(classes)[phi.argmax(1)]],
                     "ambiguous")
    out["group"] = np.where(is_ref, "reference", group)
    out.to_csv(os.path.join(args.output_dir, "class_probabilities.csv"), index=False)

    if (~is_ref).any():
        counts = out.loc[~is_ref, "group"].value_counts()
        print("classified points: " + ", ".join(f"{g} {c}" for g, c in counts.items()))
    print(f"results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
