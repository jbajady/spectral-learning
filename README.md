# Spectral Learning: PCA and SVD

A from-scratch implementation of Principal Component Analysis (PCA) and Singular Value Decomposition (SVD) for the UCI Wine Quality dataset. NumPy performs matrix operations, covariance/eigenvalue decomposition, and SVD. Scikit-learn is used only for K-means clustering and clustering metrics.

## Learning Objectives

- Understand mean centering and covariance calculation.
- Apply NumPy eigenvalue decomposition for PCA.
- Apply NumPy singular value decomposition for SVD.
- Compare variance retention and latent structures.
- Cluster and visualize reduced-dimensional wine data.
- Evaluate clustering separability and quality-label agreement.

## Project Structure

```text
spectral-learning/
├── data/
│   ├── winequality-red.csv
│   ├── winequality-white.csv
│   └── wine_quality.csv
├── models/
│   ├── pca_model.py
│   ├── svd_model.py
│   └── __init__.py
├── utils/
│   ├── data_loader.py
│   ├── matrix_operations.py
│   ├── clustering.py
│   ├── visualization.py
│   ├── errors.py
│   ├── logging_config.py
│   └── __init__.py
├── tests/
│   └── test_error_handling.py
├── docs/
│   ├── pca_doc.md
│   └── svd_doc.md
├── main.py
├── requirements.txt
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
cd /home/jbajady/Desktop/spectral-learning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The main workflow:

1. Loads red and white wine CSV files and combines them if needed.
2. Removes/medians missing numeric values and extracts numeric features.
3. Standardizes features with mean zero and unit variance.
4. Fits PCA using covariance eigenvalue decomposition.
5. Fits SVD using NumPy singular value decomposition.
6. Retains three components, runs K-means, and calculates metrics.
7. Saves visualizations in `outputs/`.

## PCA

PCA centers the feature matrix, constructs its covariance matrix, computes eigenvalues and eigenvectors with `numpy.linalg.eig`, sorts components by decreasing eigenvalue, and projects data onto the selected eigenvectors. Each explained-variance ratio is an eigenvalue divided by the sum of the positive eigenvalues.

## SVD

SVD decomposes $X \approx U_kS_kV_k^T$ using `numpy.linalg.svd`. Dimensionality reduction projects $X$ onto $V_k^T`. Reconstruction uses $XV_kV_k^T`. On standardized data, PCA and SVD generally produce equivalent subspaces, although component signs and rotations can differ.

## Choosing Components

The default retains three components. It preserves approximately 64.36% of the standardized dataset variance and supports interpretable 2D/3D visualization. Increase or decrease `N_COMPONENTS` in `main.py`, then inspect the cumulative variance plot. Cross-validation or reconstruction error can help prevent retaining too many components.

## Evaluation Results

The application prints:

- PCA and SVD retained variance
- Cumulative variance for each method
- Silhouette score
- Adjusted Rand score against wine quality labels
- Numeric feature names

Plots saved to `outputs/`:

- `variance_comparison.png`
- `pca_clusters.png`
- `svd_clusters.png`
- `pca_projection.png` when the PCA helper is called
- `svd_projection.png` when the SVD helper is called

## Error Handling

The project separates custom exceptions for data loading, matrices, PCA, SVD, clustering, and visualization. Invalid dimensions, missing data, non-numeric matrices, singularities, not-fitted models, and feature mismatches raise clear project-specific errors.

## Dataset

Source: [UCI Wine Quality Dataset](https://archive.ics.uci.edu/dataset/186/wine+quality). The original wine quality field is used only as evaluation labels, not as a decomposition feature.