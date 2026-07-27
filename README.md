# Supervised Learning from Scratch

From-scratch implementations of classical machine-learning algorithms using
NumPy and SciPy. The repository focuses on the numerical foundations behind
regression and classification, with reproducible experiments, automated tests,
and comparisons against scikit-learn.

## What is implemented

| Area | Implementation | Method |
| --- | --- | --- |
| Regression | Ordinary Least Squares | Normal equations with a pseudoinverse fallback |
| Optimization | Linear Regression with Gradient Descent | Vectorized full-batch updates |
| Regularization | Ridge Regression | Closed-form L2-regularized solution |
| Regularization | Lasso Regression | Cyclic coordinate descent |
| Classification | Logistic Regression | Binary and multiclass one-vs-rest optimization |
| Classification | Gaussian Naive Bayes | Numerically stable log-space inference |
| Classification | Multinomial Naive Bayes | Sparse counts, Laplace smoothing, and log-space inference |
| Text features | Bag-of-Words and TF-IDF | Custom sparse feature transformers |
| Heteroscedastic regression | Weighted Least Squares | Weighted normal equations |

scikit-learn is used for datasets, reference models, and evaluation—not for
the core model implementations.

## Highlights

- All core estimators expose familiar `fit`, `predict`, and, where applicable,
  `predict_proba` APIs.
- Numerical validation compares custom implementations directly with
  scikit-learn.
- Preprocessing is fitted inside each cross-validation fold to prevent data
  leakage.
- Sparse matrices are supported by the custom text pipeline and Naive Bayes
  models.
- Random operations use a fixed seed (`42`) for reproducible experiments.
- The test suite currently contains 22 passing tests.

## Selected results

| Experiment | Result |
| --- | --- |
| OLS validation | Matched scikit-learn to numerical precision |
| Polynomial regression | Degree 8 achieved the lowest validation MSE: `0.7457` |
| Ridge cross-validation | Best lambda: `11.2884`; validation RMSE: `0.7282` |
| Wine classification | Multiclass logistic regression achieved `1.000` test accuracy |
| 20 Newsgroups | TF-IDF logistic regression achieved F1 `0.9136` and AUC-ROC `0.9781` |
| 20 Newsgroups | Multinomial Naive Bayes achieved F1 `0.9176` and AUC-ROC `0.9805` |

These values come from the saved notebook run and should be interpreted in the
context of its documented train/test splits.

## Repository structure

```text
.
|-- src/
|   |-- linear_regression.py
|   |-- linear_regression_gd.py
|   |-- ridge_regression.py
|   |-- lasso_regression.py
|   |-- logistic_regression.py
|   |-- naive_bayes.py
|   |-- multinomial_naive_bayes.py
|   |-- text_features.py
|   `-- weighted_linear_regression.py
|-- tests/
|   `-- test_linear_models.py
|-- notebooks/
|   `-- supervised_learning_analysis.ipynb
|-- figures/
|-- docs/
|   `-- report.pdf
|-- requirements.txt
|-- requirements-dev.txt
`-- README.md
```

## Getting started

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/<your-username>/supervised-learning-from-scratch.git
cd supervised-learning-from-scratch

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

## Quick example

```python
import numpy as np

from src.linear_regression import LinearRegression

X = np.array([[1.0], [2.0], [3.0], [4.0]])
y = np.array([3.0, 5.0, 7.0, 9.0])

model = LinearRegression().fit(X, y)
predictions = model.predict(np.array([[5.0], [6.0]]))

print(predictions)  # [11. 13.]
```

The remaining estimators follow the same interface. See
[`tests/test_linear_models.py`](tests/test_linear_models.py) for compact usage
examples and edge-case checks.

## Run the tests

From the repository root:

```bash
python -m pytest -q
```

Expected result:

```text
22 passed
```

The tests cover numerical agreement with scikit-learn, multiclass
classification, sparse inputs, invalid data, convergence, and estimator state
validation.

## Reproduce the experiments

Open
[`notebooks/supervised_learning_analysis.ipynb`](notebooks/supervised_learning_analysis.ipynb)
and run all cells from top to bottom. The notebook regenerates the vector
graphics stored in [`figures/`](figures/).

The first run requires internet access if the California Housing and
20 Newsgroups datasets are not already available in the local scikit-learn
cache.

Selected visualizations:

- [Gradient-descent convergence](figures/linear_gd_mse.pdf)
- [Ridge hyperparameter search](figures/ridge_hyperparameter_search.pdf)
- [Regularization paths](figures/california_regularization_paths.pdf)
- [Text-classification ROC curves](figures/text_roc_curves.pdf)
- [Probability calibration](figures/text_calibration.pdf)

For a concise discussion of the methodology, results, and model trade-offs,
see the [project report](docs/report.pdf).

## Design notes

- Intercepts are excluded from regularization.
- Lasso standardizes features before coordinate-descent updates.
- Logistic regression uses stable sigmoid calculations and supports
  multiclass one-vs-rest classification.
- Gaussian and Multinomial Naive Bayes normalize posterior probabilities with
  log-sum-exp.
- Weighted least squares applies square-root sample weights without allocating
  a dense diagonal weight matrix.
- The custom ROC calculation handles tied prediction scores as groups.

## Limitations and possible extensions

- The project is educational and is not intended to replace production-grade
  libraries.
- Additional solvers such as stochastic gradient descent and softmax
  regression would broaden the optimization comparison.
- Repeated cross-validation could provide uncertainty estimates for the
  reported metrics.
- Packaging the estimators as an installable Python library would make reuse
  easier.

## Project scope

This project builds the main numerical components of a classical
machine-learning workflow from first principles:

1. Regression models are implemented with closed-form solvers, gradient
   descent, coordinate descent, and sample weighting.
2. Classification models cover discriminative and probabilistic approaches,
   including binary, multiclass, dense, and sparse inputs.
3. Custom Bag-of-Words and TF-IDF transformers connect raw text to the
   classification pipeline.
4. Every implementation is checked against a trusted reference or a known
   numerical result.
5. Experiments evaluate convergence, regularization, generalization,
   calibration, and model-selection trade-offs on real datasets.

The result is an end-to-end, reproducible study of how classical
machine-learning models work internally—not only how to call them through a
library.
