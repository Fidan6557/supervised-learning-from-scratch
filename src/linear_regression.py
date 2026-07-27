"""Ordinary least squares linear regression."""

import numpy as np
from numpy.typing import NDArray


class LinearRegression:
    """Linear regression fitted with the normal equations."""

    def __init__(self) -> None:
        """Create an unfitted model."""
        self.weights_: NDArray[np.float64] | None = None
        self.intercept_: float | None = None
        self.coef_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "LinearRegression":
        """Fit the model with a vectorized normal-equation solve."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        elif y.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        if X.shape[0] == 0:
            raise ValueError("X and y cannot be empty.")

        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values.")

        self.n_features_in_ = X.shape[1]

        ones = np.ones((X.shape[0], 1), dtype=np.float64)
        X_augmented = np.hstack((ones, X))

        gram_matrix = X_augmented.T @ X_augmented
        right_hand_side = X_augmented.T @ y

        try:
            self.weights_ = np.linalg.solve(
                gram_matrix,
                right_hand_side,
            )
        except np.linalg.LinAlgError:
            self.weights_ = (
                np.linalg.pinv(gram_matrix) @ right_hand_side
            )

        self.intercept_ = float(self.weights_[0])
        self.coef_ = self.weights_[1:].copy()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions for a two-dimensional feature matrix."""
        if self.weights_ is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, "
                f"but received {X.shape[1]}."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        return self.intercept_ + X @ self.coef_
