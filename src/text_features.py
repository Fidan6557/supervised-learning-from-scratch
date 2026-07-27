"""Bag-of-words and TF-IDF feature extraction."""

from collections import Counter
import re
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy import sparse


class BagOfWords:
    """Build a frequency-ranked vocabulary and sparse count vectors."""

    def __init__(self, max_features: int = 5000) -> None:
        """Store the maximum vocabulary size."""
        if max_features <= 0:
            raise ValueError("max_features must be positive.")

        self.max_features = int(max_features)
        self.vocabulary_: dict[str, int] | None = None
        self.feature_names_: NDArray[np.str_] | None = None
        self._token_pattern = re.compile(r"(?u)\b[a-zA-Z]{2,}\b")

    def fit(self, documents: Iterable[str]) -> "BagOfWords":
        """
        Learn the most frequent words in the training corpus.

        Frequency ties are broken alphabetically so the vocabulary is stable
        across runs.
        """
        document_list = self._validate_documents(documents)
        frequencies: Counter[str] = Counter()
        for document in document_list:
            frequencies.update(self._tokenize(document))

        ranked_words = sorted(
            frequencies.items(),
            key=lambda item: (-item[1], item[0]),
        )[: self.max_features]
        words = [word for word, _ in ranked_words]
        self.vocabulary_ = {
            word: index for index, word in enumerate(words)
        }
        self.feature_names_ = np.asarray(words, dtype=np.str_)
        return self

    def transform(self, documents: Iterable[str]) -> sparse.csr_matrix:
        """Convert documents to a sparse term-count matrix."""
        if self.vocabulary_ is None:
            raise RuntimeError(
                "BagOfWords must be fitted before transform."
            )

        document_list = self._validate_documents(documents)
        row_indices: list[int] = []
        column_indices: list[int] = []
        values: list[int] = []

        for row_index, document in enumerate(document_list):
            document_counts = Counter(self._tokenize(document))
            for token, count in document_counts.items():
                column_index = self.vocabulary_.get(token)
                if column_index is not None:
                    row_indices.append(row_index)
                    column_indices.append(column_index)
                    values.append(count)

        return sparse.csr_matrix(
            (values, (row_indices, column_indices)),
            shape=(len(document_list), len(self.vocabulary_)),
            dtype=np.float64,
        )

    def fit_transform(
        self,
        documents: Iterable[str],
    ) -> sparse.csr_matrix:
        """Fit the vocabulary and return training count vectors."""
        document_list = self._validate_documents(documents)
        return self.fit(document_list).transform(document_list)

    def _tokenize(self, document: str) -> list[str]:
        """Lowercase and tokenize one document."""
        return self._token_pattern.findall(document.lower())

    @staticmethod
    def _validate_documents(documents: Iterable[str]) -> list[str]:
        """Materialize and validate a document iterable."""
        document_list = list(documents)
        if not document_list:
            raise ValueError("documents cannot be empty.")
        if any(not isinstance(document, str) for document in document_list):
            raise TypeError("Every document must be a string.")
        return document_list


class TfidfTransformer:
    """Convert count matrices to TF-IDF weights using the stated formula."""

    def __init__(self) -> None:
        """Create an unfitted transformer."""
        self.idf_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None

    def fit(self, counts: np.ndarray) -> "TfidfTransformer":
        """
        Learn inverse-document-frequency weights.

        The homework formula is used:
        ``idf_t = log(N / (1 + document_frequency_t))``.
        """
        count_matrix = self._validate_counts(counts)
        self.n_features_in_ = count_matrix.shape[1]
        if sparse.issparse(count_matrix):
            document_frequency = np.asarray(
                (count_matrix > 0).sum(axis=0),
                dtype=np.float64,
            ).ravel()
        else:
            document_frequency = np.count_nonzero(
                count_matrix > 0,
                axis=0,
            )

        self.idf_ = np.log(
            count_matrix.shape[0] / (1.0 + document_frequency)
        )
        return self

    def transform(
        self,
        counts: np.ndarray,
    ) -> np.ndarray | sparse.csr_matrix:
        """Multiply term frequencies by the fitted IDF weights."""
        if self.idf_ is None:
            raise RuntimeError(
                "TfidfTransformer must be fitted before transform."
            )

        count_matrix = self._validate_counts(
            counts,
            expected_features=self.n_features_in_,
        )
        if sparse.issparse(count_matrix):
            return count_matrix.multiply(self.idf_).tocsr()
        return count_matrix * self.idf_

    def fit_transform(
        self,
        counts: np.ndarray,
    ) -> np.ndarray | sparse.csr_matrix:
        """Fit IDF weights and transform the training counts."""
        return self.fit(counts).transform(counts)

    @staticmethod
    def _validate_counts(
        counts: np.ndarray,
        expected_features: int | None = None,
    ) -> np.ndarray | sparse.csr_matrix:
        """Validate a dense or sparse non-negative count matrix."""
        if sparse.issparse(counts):
            count_matrix = sparse.csr_matrix(counts, dtype=np.float64)
            if (
                not np.all(np.isfinite(count_matrix.data))
                or np.any(count_matrix.data < 0)
            ):
                raise ValueError(
                    "counts must contain finite non-negative values."
                )
        else:
            count_matrix = np.asarray(counts, dtype=np.float64)
            if count_matrix.ndim != 2:
                raise ValueError(
                    "counts must be a two-dimensional array."
                )
            if (
                not np.all(np.isfinite(count_matrix))
                or np.any(count_matrix < 0)
            ):
                raise ValueError(
                    "counts must contain finite non-negative values."
                )

        if count_matrix.shape[0] == 0 or count_matrix.shape[1] == 0:
            raise ValueError("counts cannot be empty.")
        if (
            expected_features is not None
            and count_matrix.shape[1] != expected_features
        ):
            raise ValueError(
                f"Expected {expected_features} features, "
                f"but received {count_matrix.shape[1]}."
            )
        return count_matrix
