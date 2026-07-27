"""Weighted least squares linear regression."""

import numpy as np
from numpy.typing import NDArray


class WeightedLinearRegression:
    """Linear regression fitted with positive sample weights."""

    def __init__(self) -> None:
        """Create an unfitted weighted least-squares model."""
        self.weights_: NDArray[np.float64] | None = None
        self.intercept_: float | None = None
        self.coef_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
    ) -> "WeightedLinearRegression":
        """Fit the model using the closed-form weighted normal equations.

        The implementation uses ``sqrt(sample_weight)`` to avoid explicitly
        constructing the diagonal weight matrix ``V``. This is algebraically
        equivalent to solving ``(X^T V X) w = X^T V y``.
        """
        X_array = np.asarray(X, dtype=np.float64)
        y_array = np.asarray(y, dtype=np.float64)
        weight_array = np.asarray(sample_weight, dtype=np.float64)

        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if y_array.ndim == 2 and y_array.shape[1] == 1:
            y_array = y_array.ravel()
        elif y_array.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if weight_array.ndim != 1:
            raise ValueError("sample_weight must be one-dimensional.")
        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if X_array.shape[0] != weight_array.shape[0]:
            raise ValueError(
                "sample_weight must contain one value per training sample."
            )
        if X_array.shape[0] == 0 or X_array.shape[1] == 0:
            raise ValueError("X and y cannot be empty.")
        if not np.all(np.isfinite(X_array)) or not np.all(np.isfinite(y_array)):
            raise ValueError("X and y must contain only finite values.")
        if not np.all(np.isfinite(weight_array)):
            raise ValueError("sample_weight must contain only finite values.")
        if np.any(weight_array <= 0.0):
            raise ValueError("All sample weights must be strictly positive.")

        self.n_features_in_ = X_array.shape[1]
        X_augmented = np.column_stack(
            (np.ones(X_array.shape[0], dtype=np.float64), X_array)
        )

        sqrt_weight = np.sqrt(weight_array)
        weighted_X = X_augmented * sqrt_weight[:, None]
        weighted_y = y_array * sqrt_weight
        gram_matrix = weighted_X.T @ weighted_X
        right_hand_side = weighted_X.T @ weighted_y

        try:
            self.weights_ = np.linalg.solve(gram_matrix, right_hand_side)
        except np.linalg.LinAlgError:
            self.weights_ = np.linalg.pinv(gram_matrix) @ right_hand_side

        self.intercept_ = float(self.weights_[0])
        self.coef_ = self.weights_[1:].copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions for a two-dimensional feature matrix."""
        if self.weights_ is None:
            raise RuntimeError("The model must be fitted before prediction.")

        X_array = np.asarray(X, dtype=np.float64)
        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, "
                f"but received {X_array.shape[1]}."
            )
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values.")

        return self.intercept_ + X_array @ self.coef_
