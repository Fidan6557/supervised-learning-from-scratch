"""Lasso regression with cyclic coordinate descent."""

import numpy as np
from numpy.typing import NDArray


class LassoRegression:
    """Lasso model that standardizes features during fitting."""

    def __init__(
        self,
        lambda_: float = 1.0,
        max_iter: int = 10000,
        tol: float = 1e-4,
    ) -> None:
        """Store the penalty strength and coordinate-descent limits."""
        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative.")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive.")
        if tol < 0:
            raise ValueError("tol must be non-negative.")

        self.lambda_ = float(lambda_)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.intercept_: float | None = None
        self.coef_: NDArray[np.float64] | None = None
        self.standardized_coef_: NDArray[np.float64] | None = None
        self.feature_mean_: NDArray[np.float64] | None = None
        self.feature_scale_: NDArray[np.float64] | None = None
        self.target_mean_: float | None = None
        self.n_features_in_: int | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "LassoRegression":
        """
        Fit Lasso using cyclic coordinate descent.

        Features are centered and scaled before the updates. The coordinate
        loop follows the Lasso algorithm, while each residual update is still
        vectorized over all samples.
        """
        X_array, y_array = self._validate_training_data(X, y)
        self.n_features_in_ = X_array.shape[1]
        self.feature_mean_ = X_array.mean(axis=0)
        raw_scale = X_array.std(axis=0)
        self.feature_scale_ = np.where(raw_scale > 0.0, raw_scale, 1.0)
        X_standardized = (
            X_array - self.feature_mean_
        ) / self.feature_scale_

        self.target_mean_ = float(y_array.mean())
        y_centered = y_array - self.target_mean_
        weights = np.zeros(self.n_features_in_, dtype=np.float64)
        residual = y_centered.copy()
        squared_norms = np.sum(X_standardized**2, axis=0)
        self.converged_ = False

        for iteration in range(1, self.max_iter + 1):
            max_change = 0.0

            for feature_index in range(self.n_features_in_):
                feature = X_standardized[:, feature_index]
                old_weight = weights[feature_index]
                residual += feature * old_weight
                correlation = float(feature @ residual)

                if squared_norms[feature_index] == 0.0:
                    new_weight = 0.0
                else:
                    new_weight = (
                        self._soft_threshold(
                            correlation,
                            self.lambda_,
                        )
                        / squared_norms[feature_index]
                    )

                weights[feature_index] = new_weight
                residual -= feature * new_weight
                max_change = max(
                    max_change,
                    abs(new_weight - old_weight),
                )

            if max_change < self.tol:
                self.converged_ = True
                self.n_iter_ = iteration
                break
        else:
            self.n_iter_ = self.max_iter

        self.standardized_coef_ = weights
        self.coef_ = weights / self.feature_scale_
        self.intercept_ = float(
            self.target_mean_ - self.feature_mean_ @ self.coef_
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions on the original feature scale."""
        if self.coef_ is None:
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
    def _soft_threshold(value: float, threshold: float) -> float:
        """Soft-threshold one coordinate update."""
        return float(
            np.sign(value) * max(abs(value) - threshold, 0.0)
        )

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
