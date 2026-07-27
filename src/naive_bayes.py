"""Gaussian Naive Bayes using log-space inference."""

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.special import logsumexp


class GaussianNaiveBayes:
    """Gaussian Naive Bayes classifier for dense or sparse features."""

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        """Store the amount of variance smoothing used during fitting."""
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be non-negative.")

        self.var_smoothing = float(var_smoothing)
        self.classes_: NDArray | None = None
        self.class_prior_: NDArray[np.float64] | None = None
        self.theta_: NDArray[np.float64] | None = None
        self.var_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None
        self.epsilon_: float | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "GaussianNaiveBayes":
        """Estimate class priors, means, and variances."""
        X_matrix = self._validate_feature_matrix(X)
        y_array = np.asarray(y)
        if y_array.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if X_matrix.shape[0] != y_array.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        self.classes_, class_counts = np.unique(
            y_array,
            return_counts=True,
        )
        self.n_features_in_ = X_matrix.shape[1]
        self.class_prior_ = class_counts.astype(np.float64) / y_array.size

        global_variance = self._variance(X_matrix)
        largest_variance = float(np.max(global_variance))
        self.epsilon_ = max(
            self.var_smoothing * largest_variance,
            np.finfo(np.float64).eps,
        )

        means: list[NDArray[np.float64]] = []
        variances: list[NDArray[np.float64]] = []
        for class_label in self.classes_:
            class_matrix = X_matrix[y_array == class_label]
            class_mean = self._mean(class_matrix)
            class_variance = self._variance(
                class_matrix,
                mean=class_mean,
            )
            means.append(class_mean)
            variances.append(class_variance + self.epsilon_)

        self.theta_ = np.vstack(means)
        self.var_ = np.vstack(variances)
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """Return normalized log posterior probabilities."""
        joint_log_likelihood = self._joint_log_likelihood(X)
        return joint_log_likelihood - logsumexp(
            joint_log_likelihood,
            axis=1,
            keepdims=True,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return posterior class probabilities."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for dense or sparse feature input."""
        joint_log_likelihood = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(joint_log_likelihood, axis=1)]

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """Compute unnormalized log posteriors without probability products."""
        self._check_is_fitted()
        X_matrix = self._validate_feature_matrix(
            X,
            expected_features=self.n_features_in_,
        )
        inverse_variance = 1.0 / self.var_
        linear_weights = self.theta_ * inverse_variance
        constants = (
            np.log(self.class_prior_)
            - 0.5
            * np.sum(
                np.log(2.0 * np.pi * self.var_)
                + self.theta_**2 * inverse_variance,
                axis=1,
            )
        )

        if sparse.issparse(X_matrix):
            quadratic = X_matrix.multiply(X_matrix) @ inverse_variance.T
        else:
            quadratic = (X_matrix**2) @ inverse_variance.T
        linear = X_matrix @ linear_weights.T

        return (
            np.asarray(linear, dtype=np.float64)
            - 0.5 * np.asarray(quadratic, dtype=np.float64)
            + constants
        )

    @staticmethod
    def _mean(
        X: np.ndarray | sparse.spmatrix,
    ) -> NDArray[np.float64]:
        """Compute feature means for dense or sparse input."""
        return np.asarray(X.mean(axis=0), dtype=np.float64).ravel()

    @classmethod
    def _variance(
        cls,
        X: np.ndarray | sparse.spmatrix,
        mean: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute population feature variances without densifying input."""
        if mean is None:
            mean = cls._mean(X)
        if sparse.issparse(X):
            second_moment = np.asarray(
                X.multiply(X).mean(axis=0),
                dtype=np.float64,
            ).ravel()
        else:
            second_moment = np.mean(X**2, axis=0)
        return np.maximum(second_moment - mean**2, 0.0)

    @staticmethod
    def _validate_feature_matrix(
        X: np.ndarray,
        expected_features: int | None = None,
    ) -> np.ndarray | sparse.csr_matrix:
        """Validate a dense or sparse feature matrix."""
        if sparse.issparse(X):
            X_matrix = sparse.csr_matrix(X, dtype=np.float64)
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
        if (
            self.classes_ is None
            or self.theta_ is None
            or self.var_ is None
        ):
            raise RuntimeError(
                "The model must be fitted before prediction."
            )
