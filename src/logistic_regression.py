"""Binary and one-vs-rest logistic regression."""

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.special import expit


class LogisticRegression:
    """Logistic regression trained with vectorized batch gradient descent."""

    def __init__(
        self,
        lr: float = 0.1,
        lambda_: float = 0.0,
        max_iter: int = 1000,
    ) -> None:
        """Store the learning rate, L2 penalty, and iteration limit."""
        if lr <= 0:
            raise ValueError("lr must be positive.")
        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative.")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive.")

        self.lr = float(lr)
        self.lambda_ = float(lambda_)
        self.max_iter = int(max_iter)
        self.classes_: NDArray | None = None
        self.weights_: NDArray[np.float64] | None = None
        self.intercept_: float | NDArray[np.float64] | None = None
        self.coef_: NDArray[np.float64] | None = None
        self.loss_history_: list[list[float]] = []
        self.n_iter_: int | NDArray[np.int64] = 0
        self.n_features_in_: int | None = None
        self._is_binary: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "LogisticRegression":
        """
        Fit binary or multiclass one-vs-rest logistic regression.

        The intercept is added as a column of ones and is not included in the
        L2 penalty.
        """
        X_matrix = self._validate_feature_matrix(X)
        y_array = np.asarray(y)
        if y_array.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if X_matrix.shape[0] != y_array.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples."
            )
        if y_array.size == 0:
            raise ValueError("X and y cannot be empty.")

        self.classes_ = np.unique(y_array)
        if self.classes_.size < 2:
            raise ValueError("y must contain at least two classes.")

        self.n_features_in_ = X_matrix.shape[1]
        X_augmented = self._add_intercept_column(X_matrix)
        self._is_binary = self.classes_.size == 2
        target_classes = (
            self.classes_[1:]
            if self._is_binary
            else self.classes_
        )

        fitted_weights: list[NDArray[np.float64]] = []
        iteration_counts: list[int] = []
        self.loss_history_ = []

        for class_label in target_classes:
            binary_target = (y_array == class_label).astype(np.float64)
            weights, history, n_iter = self._fit_binary_classifier(
                X_augmented,
                binary_target,
            )
            fitted_weights.append(weights)
            self.loss_history_.append(history)
            iteration_counts.append(n_iter)

        weight_matrix = np.vstack(fitted_weights)
        if self._is_binary:
            self.weights_ = weight_matrix[0]
            self.intercept_ = float(weight_matrix[0, 0])
            self.coef_ = weight_matrix[0, 1:].copy()
            self.n_iter_ = iteration_counts[0]
        else:
            self.weights_ = weight_matrix
            self.intercept_ = weight_matrix[:, 0].copy()
            self.coef_ = weight_matrix[:, 1:].copy()
            self.n_iter_ = np.asarray(iteration_counts, dtype=np.int64)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Estimate class probabilities.

        Binary output has two columns ordered as ``classes_``. Multiclass
        one-vs-rest sigmoid scores are normalized row by row.
        """
        self._check_is_fitted()
        X_matrix = self._validate_feature_matrix(
            X,
            expected_features=self.n_features_in_,
        )
        X_augmented = self._add_intercept_column(X_matrix)

        if self._is_binary:
            positive_probability = expit(X_augmented @ self.weights_)
            positive_probability = np.asarray(
                positive_probability,
                dtype=np.float64,
            ).ravel()
            return np.column_stack(
                (1.0 - positive_probability, positive_probability)
            )

        scores = X_augmented @ self.weights_.T
        probabilities = expit(np.asarray(scores, dtype=np.float64))
        row_sums = probabilities.sum(axis=1, keepdims=True)
        return probabilities / np.maximum(
            row_sums,
            np.finfo(np.float64).tiny,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for dense or sparse feature input."""
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def _fit_binary_classifier(
        self,
        X_augmented: np.ndarray | sparse.spmatrix,
        target: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], list[float], int]:
        """Fit one binary problem used by the binary and OvR cases."""
        n_samples, n_parameters = X_augmented.shape
        weights = np.zeros(n_parameters, dtype=np.float64)
        history: list[float] = []
        tolerance = 1e-8

        for iteration in range(1, self.max_iter + 1):
            scores = np.asarray(
                X_augmented @ weights,
                dtype=np.float64,
            ).ravel()
            probabilities = expit(scores)
            errors = probabilities - target
            gradient = np.asarray(
                X_augmented.T @ errors,
                dtype=np.float64,
            ).ravel() / n_samples
            gradient[1:] += (
                self.lambda_ / n_samples
            ) * weights[1:]

            new_weights = weights - self.lr * gradient
            new_scores = np.asarray(
                X_augmented @ new_weights,
                dtype=np.float64,
            ).ravel()
            data_loss = np.mean(
                np.logaddexp(0.0, new_scores) - target * new_scores
            )
            penalty = (
                self.lambda_
                / (2.0 * n_samples)
                * float(new_weights[1:] @ new_weights[1:])
            )
            loss = float(data_loss + penalty)
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "Gradient descent diverged; reduce the learning rate."
                )
            history.append(loss)

            update_norm = float(np.linalg.norm(new_weights - weights))
            weights = new_weights
            if update_norm < tolerance:
                return weights, history, iteration

        return weights, history, self.max_iter

    @staticmethod
    def _add_intercept_column(
        X: np.ndarray | sparse.spmatrix,
    ) -> np.ndarray | sparse.spmatrix:
        """Add the intercept column to a dense or sparse matrix."""
        ones = np.ones((X.shape[0], 1), dtype=np.float64)
        if sparse.issparse(X):
            return sparse.hstack((ones, X), format="csr")
        return np.column_stack((ones, X))

    @staticmethod
    def _validate_feature_matrix(
        X: np.ndarray,
        expected_features: int | None = None,
    ) -> np.ndarray | sparse.csr_matrix:
        """Validate a dense or sparse feature matrix."""
        if sparse.issparse(X):
            X_matrix = sparse.csr_matrix(X, dtype=np.float64)
            if X_matrix.ndim != 2:
                raise ValueError("X must be a two-dimensional array.")
            if not np.all(np.isfinite(X_matrix.data)):
                raise ValueError("X must contain only finite values.")
        else:
            X_matrix = np.asarray(X, dtype=np.float64)
            if X_matrix.ndim != 2:
                raise ValueError("X must be a two-dimensional array.")
            if not np.all(np.isfinite(X_matrix)):
                raise ValueError("X must contain only finite values.")

        if X_matrix.shape[0] == 0 or X_matrix.shape[1] == 0:
            raise ValueError("X cannot be empty.")
        if (
            expected_features is not None
            and X_matrix.shape[1] != expected_features
        ):
            raise ValueError(
                f"Expected {expected_features} features, "
                f"but received {X_matrix.shape[1]}."
            )
        return X_matrix

    def _check_is_fitted(self) -> None:
        """Guard prediction methods before fitting."""
        if self.weights_ is None or self.classes_ is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )
