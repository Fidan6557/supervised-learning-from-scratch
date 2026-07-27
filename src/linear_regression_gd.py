"""Linear regression fitted with batch gradient descent."""

import numpy as np
from numpy.typing import NDArray


class LinearRegressionGD:
    """OLS-style linear regression trained with full-batch updates."""

    def __init__(
        self,
        lr: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        """Store the learning rate and stopping rule for gradient descent."""
        if lr <= 0:
            raise ValueError("lr must be positive.")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive.")
        if tol < 0:
            raise ValueError("tol must be non-negative.")

        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.weights_: NDArray[np.float64] | None = None
        self.intercept_: float | None = None
        self.coef_: NDArray[np.float64] | None = None
        self.mse_history_: list[float] = []
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.n_features_in_: int | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "LinearRegressionGD":
        """
        Fit the model by minimizing mean squared error.

        A column of ones is added for the intercept. Each update uses the
        whole training batch, so the gradient is a matrix product rather than
        a loop over samples.
        """
        X_array, y_array = self._validate_training_data(X, y)
        n_samples, self.n_features_in_ = X_array.shape
        X_augmented = np.column_stack(
            (np.ones(n_samples, dtype=np.float64), X_array)
        )

        weights = np.zeros(X_augmented.shape[1], dtype=np.float64)
        self.mse_history_ = []
        self.converged_ = False

        for iteration in range(1, self.max_iter + 1):
            residuals = X_augmented @ weights - y_array
            gradient = (2.0 / n_samples) * (X_augmented.T @ residuals)
            new_weights = weights - self.lr * gradient
            new_residuals = X_augmented @ new_weights - y_array
            mse = float(np.mean(new_residuals**2))

            if not np.isfinite(mse):
                raise FloatingPointError(
                    "Gradient descent diverged; reduce the learning rate."
                )

            self.mse_history_.append(mse)
            update_norm = float(np.linalg.norm(new_weights - weights))
            weights = new_weights

            if update_norm < self.tol:
                self.converged_ = True
                self.n_iter_ = iteration
                break
        else:
            self.n_iter_ = self.max_iter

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
