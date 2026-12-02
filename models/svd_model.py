import numpy as np


class SVD:
    def __init__(self, n_components):
        if (
            isinstance(n_components, bool)
            or not isinstance(n_components, (int, np.integer))
            or n_components < 1
        ):
            raise ValueError("n_components must be a positive integer.")

        self.n_components = int(n_components)
        self.U = None
        self.S = None
        self.Vt = None
        self.singular_values = None
        self.n_features_in_ = None

    @staticmethod
    def _validate_matrix(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional matrix.")
        if 0 in X.shape:
            raise ValueError("X must contain at least one row and one feature.")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values.")
        return X

    def _check_fitted(self):
        if self.Vt is None:
            raise RuntimeError("The SVD model must be fitted before use.")

    def fit(self, X):
        X = self._validate_matrix(X)
        max_components = min(X.shape)
        if self.n_components > max_components:
            raise ValueError(
                f"n_components must be no greater than min(X.shape) "
                f"({max_components})."
            )

        U, singular_values, Vt = np.linalg.svd(X, full_matrices=False)
        self.U = U[:, :self.n_components]
        self.S = singular_values[:self.n_components]
        self.Vt = Vt[:self.n_components, :]
        self.singular_values = singular_values
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        self._check_fitted()
        X = self._validate_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have {self.n_features_in_} features; got {X.shape[1]}."
            )
        return X @ self.Vt.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_reduced):
        self._check_fitted()
        X_reduced = self._validate_matrix(X_reduced)
        if X_reduced.shape[1] != self.n_components:
            raise ValueError(
                f"X_reduced must have {self.n_components} components; "
                f"got {X_reduced.shape[1]}."
            )
        return X_reduced @ self.Vt

    def reconstruct(self, X):
        return self.inverse_transform(self.transform(X))

    def evaluation_variance_explained(self):
        self._check_fitted()
        total_variance = np.sum(self.singular_values ** 2)
        if total_variance == 0:
            raise ValueError("Explained variance is undefined for a zero matrix.")
        return self.S ** 2 / total_variance
