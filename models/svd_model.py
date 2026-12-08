import numbers

import numpy as np

from utils.errors import SVDError


class SVD:
    def __init__(self, n_components):
        if (not isinstance(n_components, numbers.Integral)
                or isinstance(n_components, bool)
                or n_components <= 0):
            raise SVDError("n_components must be a positive integer")

        self.n_components = int(n_components)
        self.U = None
        self.S = None
        self.Vt = None
        self.singular_values = None
        self.n_features_in_ = None
        self.explained_variance_ratio_ = None

    @staticmethod
    def _validate_matrix(X, name="X"):
        try:
            matrix = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as error:
            raise SVDError(f"{name} must contain numeric values") from error

        if matrix.ndim != 2:
            raise SVDError(f"{name} must be a 2-dimensional array")
        if matrix.shape[0] == 0:
            raise SVDError(f"{name} must contain at least one row")
        if matrix.shape[1] == 0:
            raise SVDError(f"{name} must contain at least one feature")
        if not np.isfinite(matrix).all():
            raise SVDError(f"{name} must not contain NaN or infinite values")
        return matrix

    def _require_fitted(self):
        if self.Vt is None:
            raise SVDError("SVD has not been fitted. Call fit(X) first.")

    def fit(self, X):
        X = self._validate_matrix(X)
        max_components = min(X.shape)
        if self.n_components > max_components:
            raise SVDError(
                f"n_components ({self.n_components}) cannot exceed "
                f"the maximum possible components ({max_components})"
            )

        try:
            U, singular_values, Vt = np.linalg.svd(X, full_matrices=False)
        except np.linalg.LinAlgError as error:
            raise SVDError("SVD computation failed for the supplied matrix") from error

        self.U = U[:, :self.n_components]
        self.S = singular_values[:self.n_components]
        self.Vt = Vt[:self.n_components, :]
        self.singular_values = singular_values
        self.n_features_in_ = X.shape[1]

        total_variance = np.sum(singular_values ** 2)
        if total_variance == 0:
            self.explained_variance_ratio_ = np.zeros(self.n_components)
        else:
            self.explained_variance_ratio_ = (
                singular_values[:self.n_components] ** 2
            ) / total_variance
        return self

    def transform(self, X):
        self._require_fitted()
        X = self._validate_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise SVDError(
                f"X has {X.shape[1]} features, but SVD was fitted with "
                f"{self.n_features_in_} features"
            )
        return np.dot(X, self.Vt.T)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X_reduced):
        self._require_fitted()
        X_reduced = self._validate_matrix(X_reduced, name="X_reduced")
        if X_reduced.shape[1] != self.n_components:
            raise SVDError(
                f"X_reduced must have {self.n_components} components"
            )
        return np.dot(X_reduced, self.Vt)

    def reconstruct(self, X):
        return self.inverse_transform(self.transform(X))

    def evaluation_variance_explained(self):
        self._require_fitted()
        return self.explained_variance_ratio_.copy()
