import numbers

import numpy as np

from utils.errors import PCAError


class PCA:
    """Principal Component Analysis implemented using NumPy covariance and eigendecomposition."""

    def __init__(self, n_components):
        if (not isinstance(n_components, numbers.Integral)
                or isinstance(n_components, bool)
                or n_components <= 0):
            raise PCAError("n_components must be a positive integer")

        self.n_components = int(n_components)
        self.components = None
        self.mean = None
        self.explained_variance_ratio_ = None

    @staticmethod
    def _validate_matrix(X, name="X"):
        try:
            matrix = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as error:
            raise PCAError(f"{name} must contain numeric values") from error

        if matrix.ndim != 2:
            raise PCAError(f"{name} must be a 2-dimensional array")
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise PCAError(f"{name} cannot be empty")
        if not np.isfinite(matrix).all():
            raise PCAError(f"{name} must not contain NaN or infinite values")
        return matrix

    def fit(self, X):
        X = self._validate_matrix(X)
        if self.n_components > X.shape[1]:
            raise PCAError(
                f"n_components ({self.n_components}) cannot exceed "
                f"the feature count ({X.shape[1]})"
            )

        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        covariance = np.cov(X_centered, rowvar=False)

        try:
            eigenvalues, eigenvectors = np.linalg.eig(covariance)
        except np.linalg.LinAlgError as error:
            raise PCAError("PCA eigendecomposition failed") from error

        eigenvalues = np.real(eigenvalues)
        eigenvectors = np.real(eigenvectors)
        indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[indices]
        eigenvectors = eigenvectors[:, indices]

        positive_variance = np.maximum(eigenvalues, 0)
        total_variance = np.sum(positive_variance)
        if total_variance == 0:
            ratios = np.zeros_like(positive_variance)
        else:
            ratios = positive_variance / total_variance

        self.components = eigenvectors[:, :self.n_components]
        self.explained_variance_ratio_ = ratios[:self.n_components]
        return self

    def transform(self, X):
        if self.mean is None or self.components is None:
            raise PCAError("PCA has not been fitted. Call fit(X) first.")

        X = self._validate_matrix(X)
        if X.shape[1] != self.mean.shape[0]:
            raise PCAError(
                f"X has {X.shape[1]} features, but PCA was fitted with "
                f"{self.mean.shape[0]} features"
            )
        return np.dot(X - self.mean, self.components)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X_reduced):
        if self.mean is None or self.components is None:
            raise PCAError("PCA has not been fitted. Call fit(X) first.")

        X_reduced = self._validate_matrix(X_reduced, name="X_reduced")
        if X_reduced.shape[1] != self.n_components:
            raise PCAError(f"X_reduced must have {self.n_components} components")
        return np.dot(X_reduced, self.components.T) + self.mean

    def evaluation_variance_explained(self):
        if self.explained_variance_ratio_ is None:
            raise PCAError("PCA has not been fitted. Call fit(X) first.")
        return self.explained_variance_ratio_.copy()