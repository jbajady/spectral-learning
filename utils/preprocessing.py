
import numpy as np


class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D matrix.")

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")

        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)

        if np.any(self.std_ == 0):
            raise ValueError("Constant feature detected.")

        return self

    def transform(self, X):
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted first.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.mean_):
            raise ValueError("Invalid input shape.")

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")

        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
