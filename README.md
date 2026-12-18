# MP_graph_diffusion

Graph diffusion classifier with two-stage selection of its parameters $K$ and $\nu_0$, as used in

> Park, S. A., Lupi, G., Sarkociová Remešíková, M., Nguyen-Chi, M. & Mikula, K. Macrophage plasticity through probabilistic graph diffusion classification. *Manuscript under review.*

The classifier (Mikula & Sarkociová Remešíková, [arXiv:2504.06816](https://arxiv.org/abs/2504.06816)) gives each data point a probability distribution over the classes of the reference points. $K$ and $\nu_0$ are selected on the reference points by leave-one-out, balancing the fidelity $F$ and the stability $T$ (Methods of the paper).

## Installation

Python 3 with NumPy and pandas:

```bash
pip install -r requirements.txt
```

## Demo

The folder `data/` contains demo data with two, three and four classes, made by `make_demo_data.py`. In each file, every class is a cloud of points in two dimensions (`x1`, `x2`) around its own center. The centers lie on a circle, so neighboring classes partly overlap. Each class has 40 reference points, labeled `class1`, `class2`, ..., and 10 points to classify, whose label is empty.

```bash
python main.py data/demo_2_classes.csv --output_dir results/2_classes
python main.py data/demo_3_classes.csv --output_dir results/3_classes
python main.py data/demo_4_classes.csv --output_dir results/4_classes
```

## Usage

```bash
python main.py input.csv [options]
```

| Option | Default | |
|---|---|---|
| `--output_dir` | `results` | output folder |
| `--label_col` | `label` | column with the classes of the reference points |
| `--K`, `--nu0` | selected | use given parameters instead of the selection |
| `--tau` | 0.5 | threshold for leaning toward a class |
| `--workers` | number of CPUs | processes for the selection |

## Input

A CSV file with one row per data point. The column `label` gives the class of each reference point and is empty for the points to classify. All other numeric columns are features. Each feature is min–max normalized over all rows, and the distance between points is Euclidean.

## Output

- `selection_grid.csv`: $F$, $T$ and $J_1$ on the $(K, \nu_0)$ grid.
- `selection_path.csv`: $\nu_0^*(K)$, $F$, $T$, $\hat F$, $\hat T$ and $J_2$ along the path of Stage 2.
- `class_probabilities.csv`: class probabilities of all points at the selected $(K, \nu_0)$. A point to classify is `<class>-leaning` if the probability of that class is at least `tau`, and `ambiguous` otherwise.

The grid has 81 values of $K$, chosen so that the attraction $g$ at the median distance between reference points goes from 0.8 to $10^{-7}$, and $\nu_0 = 0.20, 0.25, \dots, 10.20$. For the 247 reference trajectories of the paper, this gives $K = 0.20, 0.25, \dots, 4.20$ and the selected parameters $(K^*, \nu_0^*) = (1.10, 4.05)$.

## Data

The videos and the trajectories analyzed in the paper are available at Zenodo (https://doi.org/10.5281/zenodo.16319732), and the 63 morpho-kinetic features are described in Park et al., *Sci. Rep.* **16**, 6506 (2026), https://doi.org/10.1038/s41598-026-36624-w.

## License

This code is shared solely for research and review purposes.
It is not yet formally published, and redistribution or public sharing of the code in any form is not permitted.
Please contact the corresponding author for permissions or specific use cases.
A formal open-source license will be added after journal publication.
