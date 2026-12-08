import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .errors import ClusteringError


def run_kmeans(X, n_clusters=3, random_state=42):
    """Fit K-means to reduced data and return labels and model."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ClusteringError("X must be a non-empty 2-dimensional matrix")
    if not np.isfinite(X).all():
        raise ClusteringError("X contains NaN or infinite values")
    if not 1 < n_clusters < X.shape[0]:
        raise ClusteringError("n_clusters must be between 2 and n_samples - 1")

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)
    return labels, model


def clustering_metrics(X, predicted_labels, true_labels=None):
    """Calculate silhouette score and optional adjusted Rand score."""
    metrics = {}
    if len(np.unique(predicted_labels)) < 2:
        raise ClusteringError("At least two clusters are required for metrics")

    metrics["silhouette"] = float(silhouette_score(X, predicted_labels))
    if true_labels is not None:
        metrics["adjusted_rand"] = float(
            adjusted_rand_score(true_labels, predicted_labels)
        )
    return metrics
