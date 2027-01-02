import numpy as np

class KNNClassifier:
    def __init__(self, n_neighbors):
        if not isinstance(n_neighbors, int) or n_neighbors <= 0 :
            raise ValueError("N_neigbours has to be positive int")
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def _euclidean_distances(self, p):
        return np.sqrt(np.sum(((self.X_train-p)**2), axis=1))

    def _majority_vote(self, labels):
        vals, count = np.unique(labels, return_counts=True)
        return vals[np.argmax(count)]

    def _get_nearest_neighbors(self, p):
        return np.argsort(self._euclidean_distances(p), kind='stable')[:self.n_neighbors]

    def _predict_one(self, p):
        indices = self._get_nearest_neighbors(p)
        return self._majority_vote(self.y_train[indices])


    def fit(self, X_train, y_train):
        if X_train.ndim != 2:
            raise ValueError("X_train has to have 2 dimensions")
        if y_train.ndim != 1:
            raise ValueError("y_train has to have 1 dimension")
        if self.n_neighbors > len(X_train):
            raise ValueError("N_neighbors are larger than X_train")
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train have to be the same length")

        self.X_train = X_train
        self.y_train = y_train

        return self
    
    def predict(self, X_query):
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("Cant use predict() before fit()")
        if X_query.ndim != 2:
            raise ValueError("X_query has to have 2 dimensions")
        if X_query.shape[1:] != self.X_train.shape[1:]:
            raise ValueError("X_query has to be same n_features as X_train")
        return np.array([self._predict_one(query) for query in X_query], dtype=self.y_train.dtype)