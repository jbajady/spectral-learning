from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .errors import VisualizationError


OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def _save_and_close(filename):
    try:
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
        plt.close()
    except (OSError, RuntimeError) as error:
        plt.close("all")
        raise VisualizationError(f"Could not save visualization {filename}") from error


def plot_cumulative_variance(pca_ratios, svd_ratios):
    """Plot side-by-side individual and cumulative variance curves."""
    pca_ratios = np.asarray(pca_ratios, dtype=float)
    svd_ratios = np.asarray(svd_ratios, dtype=float)
    if pca_ratios.ndim != 1 or svd_ratios.ndim != 1:
        raise VisualizationError("Variance ratios must be one-dimensional")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, ratios, title in (
        (axes[0], pca_ratios, "PCA"),
        (axes[1], svd_ratios, "SVD"),
    ):
        components = np.arange(1, len(ratios) + 1)
        axis.bar(components, ratios, alpha=0.55, label="Individual")
        axis.plot(components, np.cumsum(ratios), marker="o", color="crimson", label="Cumulative")
        axis.set_xlabel("Component")
        axis.set_ylabel("Variance explained")
        axis.set_title(f"{title} variance")
        axis.legend()
        axis.grid(alpha=0.25)

    fig.suptitle("Variance Explained by PCA and SVD")
    _save_and_close("variance_comparison.png")


def plot_reduced_clusters(X, labels, title, filename):
    """Plot 2D or 3D K-means clusters in reduced dimensions."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if X.ndim != 2 or X.shape[0] != labels.shape[0]:
        raise VisualizationError("Reduced data and labels must have matching rows")
    if X.shape[1] < 2:
        raise VisualizationError("At least two reduced dimensions are required")

    if X.shape[1] >= 3:
        figure = plt.figure(figsize=(8, 6))
        axis = figure.add_subplot(111, projection="3d")
        scatter = axis.scatter(X[:, 0], X[:, 1], X[:, 2], c=labels, cmap="viridis", alpha=0.7)
        axis.set_xlabel("Component 1")
        axis.set_ylabel("Component 2")
        axis.set_zlabel("Component 3")
    else:
        figure, axis = plt.subplots(figsize=(8, 6))
        scatter = axis.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", alpha=0.7)
        axis.set_xlabel("Component 1")
        axis.set_ylabel("Component 2")

    axis.set_title(title)
    figure.colorbar(scatter, label="Cluster")
    _save_and_close(filename)


def visualize_svd(X, svd_model):
    """Plot original 2D data and its first two SVD components."""
    X_transformed = svd_model.transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(X[:, 0], X[:, 1], alpha=0.5)
    axes[0].set_title("Original Data")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[1].scatter(X_transformed[:, 0], X_transformed[:, 1], alpha=0.7, color="orange")
    axes[1].set_title("Transformed Data (SVD)")
    axes[1].set_xlabel("Component 1")
    axes[1].set_ylabel("Component 2")
    _save_and_close("svd_projection.png")


def visualize_pca(X, pca_model):
    """Plot original 2D data and its first two PCA components."""
    X_transformed = pca_model.transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(X[:, 0], X[:, 1], alpha=0.5)
    axes[0].set_title("Original Data")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[1].scatter(X_transformed[:, 0], X_transformed[:, 1], alpha=0.7, color="green")
    axes[1].set_title("Transformed Data (PCA)")
    axes[1].set_xlabel("Component 1")
    axes[1].set_ylabel("Component 2")
    _save_and_close("pca_projection.png")