import numpy as np
import pytest

from src.knn import KNNClassifier


def test_single_neighbor():
    X = np.array([[0, 0], [5, 5]])
    y = np.array([0, 1])

    model = KNNClassifier(n_neighbors=1)
    model.fit(X, y)

    predictions = model.predict(np.array([[0, 1]]))

    assert np.array_equal(predictions, [0])


def test_distance_tie():
    X = np.array([[0, 0], [2, 0]])
    y = np.array([9, 1])

    model = KNNClassifier(n_neighbors=1)
    model.fit(X, y)

    assert model.predict(np.array([[1, 0]]))[0] == 9


def test_voting_tie():
    X = np.array([[0, 0], [2, 0]])
    y = np.array([9, 1])

    model = KNNClassifier(n_neighbors=2)
    model.fit(X, y)

    assert model.predict(np.array([[1, 0]]))[0] == 1


def test_predict_before_fit():
    model = KNNClassifier(n_neighbors=3)

    with pytest.raises(RuntimeError):
        model.predict(np.array([[1, 2]]))


def test_invalid_k():
    with pytest.raises(ValueError):
        KNNClassifier(n_neighbors=0)