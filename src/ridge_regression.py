"""Closed-form Ridge regression."""

import numpy as np
from numpy.typing import NDArray


class RidgeRegression:
    """Ridge regression with an unpenalized intercept."""

    def __init__(self, lambda_: float = 1.0) -> None:
        """Store the L2 penalty strength."""
        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative.")

        self.lambda_ = float(lambda_)
        self.weights_: NDArray[np.float64] | None = None
        self.intercept_: float | None = None
        self.coef_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "RidgeRegression":
        """
        Fit Ridge regression with a regularized normal equation.

        The leading intercept coefficient is left out of the penalty.
        """
        X_array, y_array = self._validate_training_data(X, y)
        self.n_features_in_ = X_array.shape[1]
        X_augmented = np.column_stack(
            (np.ones(X_array.shape[0], dtype=np.float64), X_array)
        )

        penalty = np.eye(X_augmented.shape[1], dtype=np.float64)
        penalty[0, 0] = 0.0
        system_matrix = (
            X_augmented.T @ X_augmented + self.lambda_ * penalty
        )
        right_hand_side = X_augmented.T @ y_array

        try:
            weights = np.linalg.solve(system_matrix, right_hand_side)
        except np.linalg.LinAlgError:
            weights = np.linalg.pinv(system_matrix) @ right_hand_side

        self.weights_ = weights
        self.intercept_ = float(weights[0])
        self.coef_ = weights[1:].copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions for a two-dimensional feature matrix."""
        if self.weights_ is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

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

    @staticmethod
    def _validate_training_data(
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert inputs and catch shape/value problems early."""
        X_array = np.asarray(X, dtype=np.float64)
        y_array = np.asarray(y, dtype=np.float64)

        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if y_array.ndim == 2 and y_array.shape[1] == 1:
            y_array = y_array.ravel()
        elif y_array.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples."
            )
        if X_array.shape[0] == 0 or X_array.shape[1] == 0:
            raise ValueError("X and y cannot be empty.")
        if (
            not np.all(np.isfinite(X_array))
            or not np.all(np.isfinite(y_array))
        ):
            raise ValueError("X and y must contain only finite values.")

        return X_array, y_array
