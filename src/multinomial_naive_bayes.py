"""Multinomial Naive Bayes with Laplace smoothing."""

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.special import logsumexp


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes classifier for non-negative count features."""

    def __init__(self, alpha: float = 1.0) -> None:
        """Store the additive Laplace-smoothing parameter."""
        if alpha <= 0.0:
            raise ValueError("alpha must be strictly positive.")

        self.alpha = float(alpha)
        self.classes_: NDArray | None = None
        self.class_count_: NDArray[np.float64] | None = None
        self.class_log_prior_: NDArray[np.float64] | None = None
        self.feature_count_: NDArray[np.float64] | None = None
        self.feature_log_prob_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        X: np.ndarray | sparse.spmatrix,
        y: np.ndarray,
    ) -> "MultinomialNaiveBayes":
        """Estimate class priors and smoothed token probabilities."""
        X_matrix = self._validate_feature_matrix(X)
        y_array = np.asarray(y)
        if y_array.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if X_matrix.shape[0] != y_array.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        self.classes_, inverse = np.unique(y_array, return_inverse=True)
        self.n_features_in_ = X_matrix.shape[1]
        self.class_count_ = np.bincount(
            inverse,
            minlength=self.classes_.size,
        ).astype(np.float64)
        self.class_log_prior_ = np.log(
            self.class_count_ / self.class_count_.sum()
        )

        feature_counts = []
        for class_index in range(self.classes_.size):
            class_matrix = X_matrix[inverse == class_index]
            feature_counts.append(
                np.asarray(class_matrix.sum(axis=0), dtype=np.float64).ravel()
            )
        self.feature_count_ = np.vstack(feature_counts)

        smoothed_counts = self.feature_count_ + self.alpha
        smoothed_totals = smoothed_counts.sum(axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed_counts) - np.log(
            smoothed_totals
        )
        return self

    def predict_log_proba(
        self,
        X: np.ndarray | sparse.spmatrix,
    ) -> np.ndarray:
        """Return normalized log posterior probabilities."""
        joint_log_likelihood = self._joint_log_likelihood(X)
        return joint_log_likelihood - logsumexp(
            joint_log_likelihood,
            axis=1,
            keepdims=True,
        )

    def predict_proba(
        self,
        X: np.ndarray | sparse.spmatrix,
    ) -> np.ndarray:
        """Return posterior class probabilities."""
        return np.exp(self.predict_log_proba(X))

    def predict(
        self,
        X: np.ndarray | sparse.spmatrix,
    ) -> np.ndarray:
        """Predict class labels for count vectors."""
        joint_log_likelihood = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(joint_log_likelihood, axis=1)]

    def _joint_log_likelihood(
        self,
        X: np.ndarray | sparse.spmatrix,
    ) -> np.ndarray:
        """Compute unnormalized class log posteriors."""
        self._check_is_fitted()
        X_matrix = self._validate_feature_matrix(
            X,
            expected_features=self.n_features_in_,
        )
        scores = X_matrix @ self.feature_log_prob_.T
        return np.asarray(scores, dtype=np.float64) + self.class_log_prior_

    @staticmethod
    def _validate_feature_matrix(
        X: np.ndarray | sparse.spmatrix,
        expected_features: int | None = None,
    ) -> np.ndarray | sparse.csr_matrix:
        """Validate dense or sparse non-negative count features."""
        if sparse.issparse(X):
            X_matrix = sparse.csr_matrix(X, dtype=np.float64)
            if not np.all(np.isfinite(X_matrix.data)):
                raise ValueError("X must contain only finite values.")
            if np.any(X_matrix.data < 0.0):
                raise ValueError("Multinomial features must be non-negative.")
        else:
            X_matrix = np.asarray(X, dtype=np.float64)
            if X_matrix.ndim != 2:
                raise ValueError("X must be a two-dimensional array.")
            if not np.all(np.isfinite(X_matrix)):
                raise ValueError("X must contain only finite values.")
            if np.any(X_matrix < 0.0):
                raise ValueError("Multinomial features must be non-negative.")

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
            or self.class_log_prior_ is None
            or self.feature_log_prob_ is None
        ):
            raise RuntimeError("The model must be fitted before prediction.")
