# Data Complexity & Meta-Learning: How Hard Is This Dataset?

> Before choosing a model, measure the **problem**. This project describes the UCI **Wine** classification dataset with **data complexity measures** (`problexity`), **meta-features** (`pymfe`) and **instance hardness** (`pyhard`). It then uses **Instance Space Analysis** to find which algorithms do best in which regions of the data.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e)
![problexity](https://img.shields.io/badge/problexity-complexity-6a5acd)
![pymfe](https://img.shields.io/badge/pymfe-meta--features-2e8b57)
![pyhard](https://img.shields.io/badge/pyhard-instance%20hardness-b22222)

---

## Overview

Meta-learning means "learning about learning". It describes a dataset with measurable properties (meta-features) and uses them to explain or predict how algorithms will perform on it. The project asks three questions about the **UCI Wine dataset** (178 samples, 13 chemical features, 3 cultivar classes):

1. **How complex is the classification problem as a whole?** (`problexity`)
2. **What are its statistical and structural meta-features?** (`pymfe`)
3. **Which individual instances are hard to classify, and which algorithms handle them best?** (`pyhard`)

## Methodology

### 1. Dataset complexity with `problexity`
The notebook computes all **22 classical complexity measures**, grouped into six families: feature-based (F), linearity (L), neighbourhood (N), network (Density, ClsCoef, Hubs), dimensionality (T) and class imbalance (C). It then plots them on a polar chart.

| Measure | Value | Reading |
|---|:---:|---|
| Overall complexity score | **0.21** | Low overall difficulty |
| L1 / L2 (linearity) | ≈ 0.01 | The classes are almost **linearly separable** |
| F2 / F4 (feature overlap) | 0.00 | Some features alone separate the classes |
| N2 (intra/extra class distance) | 0.35 | Moderate neighbourhood overlap |
| Density | 0.91 | Dense ε-NN graph with strong intra-class clustering |
| LSC | 0.82 | Most points have close same-class neighbours |
| C1 / C2 (imbalance) | 0.01 / 0.04 | Classes are close to balanced |

### 2. Meta-features with `pymfe`
The notebook extracts the **general** and **statistical** meta-feature groups. Feature variances are very uneven (mean ≈ 7,645, std ≈ 27,500), which points to:
- **feature scaling** for distance-based models (k-NN, SVM), and
- a likely benefit from **PCA** or other dimensionality reduction.

### 3. Instance hardness with `pyhard`
- The notebook computes instance-level hardness measures (**kDN**, DCP, TD, CL, N1, N2, LSC, F1, and others) for every sample.
- It projects the data to 2D with **PCA** and colours each point by its **k-Disagreeing Neighbours (kDN)** score. 134 of the 178 instances have kDN = 0, and the hard instances sit on the borders between classes.
- It runs a full **Instance Space Analysis** (pyhard + PyISpace, see `config.yaml`) with 7 classifiers: linear SVC, RBF SVC, Random Forest, Gradient Boosting, Bagging, Logistic Regression and MLP. The analysis produces footprints that show where in the instance space each algorithm performs *good* or *best*, plus an algorithm-selection portfolio.

## Key Takeaways

- The Wine dataset is an **easy, close to linearly separable** problem. Most of the difficulty sits in a small set of **borderline instances**.
- Linear models such as **linear SVC** and **Logistic Regression** cover most of the instance space. The more complex learners add little.
- Profiling a dataset's complexity **before** modelling shows where the real difficulty is: in the instances, not the algorithm. This helps choose models and preprocessing steps.

## Repository Structure

```
Data-Complexity-Meta-Learning/
├── T02_up202108724(2).ipynb       # Main notebook: Wine dataset (problexity, pymfe, pyhard)
├── T02_up202108724.ipynb          # Early exploration on Breast Cancer Wisconsin (EDA only)
├── T02_Data_Complexity_MtL.ipynb  # Course tutorial used as reference
├── wine_data.csv                  # Exported dataset fed to pyhard
├── config.yaml / options.json     # pyhard + Instance Space Analysis configuration
├── metadata*.csv, ih.csv          # Meta-features, algorithm performance, instance hardness
├── coordinates.csv, projection_matrix.csv   # 2D instance-space projection
├── footprint_*.csv                # Per-algorithm "good"/"best" footprints
└── portfolio.csv, good_algos.csv  # Algorithm-selection results
```

## How to Run

```bash
pip install pandas scikit-learn matplotlib seaborn problexity pymfe pyhard jupyter
jupyter notebook "T02_up202108724(2).ipynb"

# Re-run the Instance Space Analysis (regenerates the CSV outputs)
pyhard --config config.yaml
```

## Tech Stack

Python · scikit-learn · pandas · Matplotlib · seaborn · problexity · pymfe · pyhard · Jupyter

---

*Individual assignment on Data Complexity and Meta-Learning (Data-Centric AI).*
