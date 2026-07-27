"""Tests for the from-scratch models and feature transformers."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.special import expit
from sklearn.datasets import load_wine
from sklearn.linear_model import (
    Lasso as SklearnLasso,
    LinearRegression as SklearnLinearRegression,
    LogisticRegression as SklearnLogisticRegression,
    Ridge as SklearnRidge,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler

from src.lasso_regression import LassoRegression
from src.linear_regression import LinearRegression
from src.linear_regression_gd import LinearRegressionGD
from src.logistic_regression import LogisticRegression
from src.naive_bayes import GaussianNaiveBayes
from src.multinomial_naive_bayes import MultinomialNaiveBayes
from src.ridge_regression import RidgeRegression
from src.text_features import BagOfWords, TfidfTransformer
from src.weighted_linear_regression import WeightedLinearRegression


@pytest.fixture
def regression_data() -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic, full-rank regression problem."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 8))
    true_weights = rng.normal(size=8)
    y = 2.5 + X @ true_weights + rng.normal(scale=0.05, size=300)
    return X, y


def test_linear_regression_matches_sklearn(
    regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """OLS predictions must match sklearn to the required tolerance."""
    X, y = regression_data
    actual = LinearRegression().fit(X, y)
    expected = SklearnLinearRegression().fit(X, y)

    assert_allclose(actual.intercept_, expected.intercept_, atol=1e-9)
    assert_allclose(actual.coef_, expected.coef_, atol=1e-9)
    assert_allclose(actual.predict(X), expected.predict(X), atol=1e-9)


def test_linear_regression_handles_collinearity() -> None:
    """The pseudoinverse fallback must remain finite for singular data."""
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    y = np.array([1.0, 2.0, 3.0])
    predictions = LinearRegression().fit(X, y).predict(X)

    assert np.all(np.isfinite(predictions))
    assert_allclose(predictions, y, atol=1e-10)


def test_linear_regression_gd_matches_closed_form(
    regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Batch GD must converge to the normal-equation solution."""
    X, y = regression_data
    closed_form = LinearRegression().fit(X, y)
    gradient_descent = LinearRegressionGD(
        lr=0.05,
        max_iter=20000,
        tol=1e-10,
    ).fit(X, y)

    assert gradient_descent.converged_
    assert gradient_descent.n_iter_ == len(
        gradient_descent.mse_history_
    )
    assert gradient_descent.mse_history_[-1] <= (
        gradient_descent.mse_history_[0]
    )
    assert_allclose(
        gradient_descent.weights_,
        closed_form.weights_,
        atol=1e-7,
    )


def test_ridge_regression_matches_sklearn(
    regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Closed-form Ridge must match sklearn with an unpenalized intercept."""
    X, y = regression_data
    actual = RidgeRegression(lambda_=2.75).fit(X, y)
    expected = SklearnRidge(alpha=2.75, solver="cholesky").fit(X, y)

    assert_allclose(actual.intercept_, expected.intercept_, atol=1e-9)
    assert_allclose(actual.coef_, expected.coef_, atol=1e-9)
    assert_allclose(actual.predict(X), expected.predict(X), atol=1e-9)


def test_lasso_matches_equivalent_sklearn_objective(
    regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Lasso agrees with sklearn after accounting for objective scaling."""
    X, y = regression_data
    X = StandardScaler().fit_transform(X)
    lambda_ = 3.0
    actual = LassoRegression(
        lambda_=lambda_,
        max_iter=10000,
        tol=1e-10,
    ).fit(X, y)
    expected = SklearnLasso(
        alpha=lambda_ / X.shape[0],
        max_iter=10000,
        tol=1e-10,
        selection="cyclic",
    ).fit(X, y)

    assert actual.converged_
    assert_allclose(actual.intercept_, expected.intercept_, atol=1e-8)
    assert_allclose(actual.coef_, expected.coef_, atol=1e-7)
    assert_allclose(actual.predict(X), expected.predict(X), atol=1e-7)


def test_binary_logistic_regression_matches_sklearn_labels() -> None:
    """Binary predictions and probabilities should agree with sklearn."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(1000, 5))
    logits = 0.3 + X @ np.array([1.5, -2.0, 0.8, 0.0, 1.0])
    y = rng.binomial(1, expit(logits))
    X = StandardScaler().fit_transform(X)

    actual = LogisticRegression(
        lr=0.5,
        lambda_=1.0,
        max_iter=10000,
    ).fit(X, y)
    expected = SklearnLogisticRegression(
        C=1.0,
        solver="newton-cg",
        max_iter=5000,
        tol=1e-10,
    ).fit(X, y)

    assert_array_equal(actual.predict(X), expected.predict(X))
    probabilities = actual.predict_proba(X)
    assert probabilities.shape == (X.shape[0], 2)
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert_allclose(
        probabilities,
        expected.predict_proba(X),
        atol=1e-6,
    )


def test_logistic_regression_supports_multiclass_ovr() -> None:
    """One-vs-rest training must produce valid multiclass probabilities."""
    X, y = load_wine(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    model = LogisticRegression(
        lr=0.2,
        lambda_=1.0,
        max_iter=3000,
    ).fit(X, y)

    probabilities = model.predict_proba(X)
    accuracy = np.mean(model.predict(X) == y)
    assert probabilities.shape == (X.shape[0], 3)
    assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert accuracy > 0.95


def test_gaussian_naive_bayes_matches_sklearn() -> None:
    """Log-space Gaussian NB must match sklearn predictions."""
    X, y = load_wine(return_X_y=True)
    actual = GaussianNaiveBayes().fit(X, y)
    expected = GaussianNB().fit(X, y)

    assert_array_equal(actual.predict(X), expected.predict(X))
    assert_allclose(
        actual.predict_proba(X),
        expected.predict_proba(X),
        atol=1e-8,
    )


def test_gaussian_naive_bayes_accepts_sparse_input() -> None:
    """Sparse text-like input should not be densified by the public API."""
    X = sparse.csr_matrix(
        [[2.0, 0.0, 1.0], [3.0, 0.0, 0.0], [0.0, 2.0, 1.0],
         [0.0, 3.0, 0.0]]
    )
    y = np.array([0, 0, 1, 1])
    model = GaussianNaiveBayes().fit(X, y)

    assert_array_equal(model.predict(X), y)
    assert np.all(np.isfinite(model.predict_log_proba(X)))



def test_weighted_linear_regression_matches_sklearn(
    regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Weighted least squares must match sklearn sample weighting."""
    X, y = regression_data
    rng = np.random.default_rng(42)
    sample_weight = rng.uniform(0.25, 3.0, size=X.shape[0])

    actual = WeightedLinearRegression().fit(X, y, sample_weight)
    expected = SklearnLinearRegression().fit(
        X,
        y,
        sample_weight=sample_weight,
    )

    assert_allclose(actual.intercept_, expected.intercept_, atol=1e-9)
    assert_allclose(actual.coef_, expected.coef_, atol=1e-9)
    assert_allclose(actual.predict(X), expected.predict(X), atol=1e-9)


def test_weighted_linear_regression_rejects_invalid_weights(
    regression_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Sample weights must be finite, positive, and correctly sized."""
    X, y = regression_data
    with pytest.raises(ValueError):
        WeightedLinearRegression().fit(X, y, np.ones(X.shape[0] - 1))
    with pytest.raises(ValueError):
        WeightedLinearRegression().fit(X, y, np.zeros(X.shape[0]))


def test_multinomial_naive_bayes_matches_sklearn() -> None:
    """Laplace-smoothed Multinomial NB must match sklearn."""
    X = sparse.csr_matrix(
        [
            [3.0, 0.0, 1.0, 0.0],
            [2.0, 1.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 1.0],
            [0.0, 2.0, 1.0, 2.0],
            [4.0, 0.0, 0.0, 1.0],
            [0.0, 4.0, 1.0, 0.0],
        ]
    )
    y = np.array([0, 0, 1, 1, 0, 1])

    actual = MultinomialNaiveBayes(alpha=1.0).fit(X, y)
    expected = MultinomialNB(alpha=1.0).fit(X, y)

    assert_array_equal(actual.predict(X), expected.predict(X))
    assert_allclose(
        actual.predict_proba(X),
        expected.predict_proba(X),
        atol=1e-12,
    )
    assert_allclose(
        actual.feature_log_prob_,
        expected.feature_log_prob_,
        atol=1e-12,
    )


def test_multinomial_naive_bayes_rejects_negative_features() -> None:
    """Multinomial NB cannot accept negative feature values."""
    X = np.array([[1.0, -1.0], [0.0, 2.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError):
        MultinomialNaiveBayes().fit(X, y)

def test_bag_of_words_and_tfidf_exact_values() -> None:
    """Vocabulary ranking, counts, and the specified IDF must be exact."""
    documents = [
        "Red blue blue.",
        "Blue green green!",
        "red green",
    ]
    vectorizer = BagOfWords(max_features=3)
    counts = vectorizer.fit_transform(documents)

    assert vectorizer.vocabulary_ == {
        "blue": 0,
        "green": 1,
        "red": 2,
    }
    assert_array_equal(
        counts.toarray(),
        np.array(
            [
                [2.0, 0.0, 1.0],
                [1.0, 2.0, 0.0],
                [0.0, 1.0, 1.0],
            ]
        ),
    )

    transformer = TfidfTransformer()
    tfidf = transformer.fit_transform(counts)
    expected_idf = np.log(3.0 / np.array([3.0, 3.0, 3.0]))
    assert_allclose(transformer.idf_, expected_idf, atol=1e-12)
    assert_allclose(
        tfidf.toarray(),
        counts.toarray() * expected_idf,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "estimator",
    [
        LinearRegression(),
        LinearRegressionGD(),
        RidgeRegression(),
        LassoRegression(),
        LogisticRegression(),
        GaussianNaiveBayes(),
        MultinomialNaiveBayes(),
        WeightedLinearRegression(),
    ],
)
def test_predict_before_fit_raises(estimator: object) -> None:
    """All estimators should fail clearly when used before fitting."""
    with pytest.raises(RuntimeError):
        estimator.predict(np.ones((2, 1)))
