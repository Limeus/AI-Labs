"""Реализации KNN, регрессий, CART, случайного леса и бустинга."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


@njit(cache=True)
def _squared_distances(queries, samples):
    """Суммируем квадраты разностей напрямую, сохраняя точность для близких точек."""
    distances = np.empty((len(queries), len(samples)), dtype=np.float64)
    for query in range(len(queries)):
        for sample in range(len(samples)):
            squared = 0.0
            for feature in range(samples.shape[1]):
                difference = queries[query, feature] - samples[sample, feature]
                squared += difference * difference
            distances[query, sample] = squared
    return distances


class _KNN(BaseEstimator):
    def __init__(self, n_neighbors=5, weights='uniform', batch_size=96):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.batch_size = batch_size

    def _fit(self, X, y):
        self.X_, self.y_ = validate_data(self, X, y, dtype=np.float64)
        if not 1 <= self.n_neighbors <= len(self.y_):
            raise ValueError('n_neighbors должно лежать от 1 до числа обучающих объектов.')
        self.X_ = np.ascontiguousarray(self.X_)

    def _neighbors(self, X):
        check_is_fitted(self, 'X_')
        X = np.ascontiguousarray(validate_data(self, X, reset=False, dtype=np.float64))
        for start in range(0, len(X), self.batch_size):
            batch = X[start:start + self.batch_size]
            distance_squared = _squared_distances(batch, self.X_)
            indices = np.argpartition(distance_squared, self.n_neighbors - 1, axis=1)[:, :self.n_neighbors]
            neighbors = self.y_[indices]
            if self.weights == 'distance':
                distances = np.sqrt(np.take_along_axis(distance_squared, indices, axis=1))
                exact = distances == 0
                weights = np.divide(1.0, distances, out=np.zeros_like(distances), where=~exact)
                has_exact = exact.any(axis=1)
                weights[has_exact] = exact[has_exact]
            else:
                weights = np.ones_like(indices, dtype=float)
            yield neighbors, weights


class KNNClassifier(ClassifierMixin, _KNN):
    def fit(self, X, y):
        self._fit(X, y)
        self.classes_, self.y_ = np.unique(self.y_, return_inverse=True)
        return self

    def predict_proba(self, X):
        probabilities = []
        for labels, weights in self._neighbors(X):
            votes = np.zeros((len(labels), len(self.classes_)))
            np.add.at(votes, (np.arange(len(labels))[:, None], labels), weights)
            probabilities.append(votes / votes.sum(axis=1, keepdims=True))
        return np.vstack(probabilities)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class KNNRegressor(RegressorMixin, _KNN):
    def fit(self, X, y):
        self._fit(X, y)
        return self

    def predict(self, X):
        return np.concatenate([np.average(values, weights=weights, axis=1)
                               for values, weights in self._neighbors(X)])


class LogisticClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, max_iter=500):
        self.C = C
        self.max_iter = max_iter

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.classes_, labels = np.unique(y, return_inverse=True)
        n_rows, n_features = X.shape
        n_classes = len(self.classes_)
        targets = np.eye(n_classes)[labels]
        penalty = 1.0 / (self.C * n_rows)

        def objective(params):
            matrix = params.reshape(n_features + 1, n_classes)
            weights, bias = matrix[:-1], matrix[-1]
            logits = X @ weights + bias
            normalizer = logsumexp(logits, axis=1)
            error = np.exp(logits - normalizer[:, None]) - targets
            loss = np.mean(normalizer - logits[np.arange(n_rows), labels])
            loss += 0.5 * penalty * np.sum(weights ** 2)
            gradient = np.vstack((X.T @ error / n_rows + penalty * weights, error.mean(axis=0)))
            return loss, gradient.ravel()

        # SciPy выполняет общий численный поиск. Формулу потерь и её градиент задаём сами.
        result = minimize(objective, np.zeros((n_features + 1) * n_classes), jac=True,
                          method='L-BFGS-B', options={'maxiter': self.max_iter, 'gtol': 1e-4})
        matrix = result.x.reshape(n_features + 1, n_classes)
        self.coef_, self.intercept_ = matrix[:-1], matrix[-1]
        self.n_iter_, self.converged_ = result.nit, result.success
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'coef_')
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return softmax(X @ self.coef_ + self.intercept_, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class LinearRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, y_numeric=True)
        X_mean, y_mean = X.mean(axis=0), y.mean()
        design, response = X - X_mean, y - y_mean
        if self.alpha > 0:
            design = np.vstack((design, np.sqrt(self.alpha) * np.eye(X.shape[1])))
            response = np.concatenate((response, np.zeros(X.shape[1])))
        self.coef_ = np.linalg.lstsq(design, response, rcond=None)[0]
        self.intercept_ = y_mean - X_mean @ self.coef_
        return self

    def predict(self, X):
        check_is_fitted(self, 'coef_')
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return X @ self.coef_ + self.intercept_


class _Binner:
    """Квантили обучающей выборки задают кандидатов на порог CART."""

    def __init__(self, max_bins):
        self.max_bins = max_bins

    def fit(self, X):
        quantiles = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        self.thresholds = []
        for column in X.T:
            unique = np.unique(column)
            if len(unique) <= self.max_bins:
                edges = unique[:-1] + np.diff(unique) / 2
            else:
                edges = np.unique(np.quantile(column, quantiles))
                edges = edges[(edges >= unique[0]) & (edges < unique[-1])]
            self.thresholds.append(edges)
        return self

    def transform(self, X):
        return np.asfortranarray(np.column_stack([np.searchsorted(edges, X[:, i], side='left')
                                                 for i, edges in enumerate(self.thresholds)]), dtype=np.uint16)


@njit(cache=True)
def _best_split(X, y, rows, features, max_bins, n_classes, min_samples_leaf):
    """Максимизируем взвешенное уменьшение Джини или суммы квадратов."""
    n = len(rows)
    best_gain, best_feature, best_threshold = 0.0, -1, -1
    for feature in features:
        counts = np.zeros(max_bins, dtype=np.int64)
        if n_classes:
            histogram = np.zeros((max_bins, n_classes), dtype=np.int64)
            total = np.zeros(n_classes, dtype=np.int64)
            left = np.zeros(n_classes, dtype=np.int64)
            for row in rows:
                bin_index, label = X[row, feature], int(y[row])
                histogram[bin_index, label] += 1
                counts[bin_index] += 1
                total[label] += 1
            parent = 0.0
            for k in range(n_classes):
                parent += total[k] ** 2 / n
            n_left = 0
            for threshold in range(max_bins - 1):
                n_left += counts[threshold]
                for k in range(n_classes):
                    left[k] += histogram[threshold, k]
                n_right = n - n_left
                if n_right < min_samples_leaf:
                    break
                if n_left >= min_samples_leaf and counts[threshold] > 0:
                    children = 0.0
                    for k in range(n_classes):
                        children += left[k] ** 2 / n_left + (total[k] - left[k]) ** 2 / n_right
                    gain = (children - parent) / n
                    if gain > best_gain + 1e-12:
                        best_gain, best_feature, best_threshold = gain, feature, threshold
        else:
            sums = np.zeros(max_bins, dtype=np.float64)
            for row in rows:
                bin_index = X[row, feature]
                counts[bin_index] += 1
                sums[bin_index] += y[row]
            total_sum = sums.sum()
            parent = total_sum ** 2 / n
            n_left, left_sum = 0, 0.0
            for threshold in range(max_bins - 1):
                n_left += counts[threshold]
                left_sum += sums[threshold]
                n_right = n - n_left
                if n_right < min_samples_leaf:
                    break
                if n_left >= min_samples_leaf and counts[threshold] > 0:
                    right_sum = total_sum - left_sum
                    gain = (left_sum ** 2 / n_left + right_sum ** 2 / n_right - parent) / n
                    if gain > best_gain + 1e-12:
                        best_gain, best_feature, best_threshold = gain, feature, threshold
    return best_feature, best_threshold


@njit(cache=True)
def _leaf_indices(X, splits):
    leaves = np.empty(len(X), dtype=np.int64)
    for i in range(len(X)):
        node = 0
        while splits[node, 0] >= 0:
            feature, threshold, left, right = splits[node]
            node = left if X[i, feature] <= threshold else right
        leaves[i] = node
    return leaves


@dataclass
class _HistogramTree:
    max_depth: int
    min_samples_leaf: int
    max_bins: int
    n_classes: int = 0
    max_features: int | None = None

    def fit(self, X, y, rows=None, rng=None):
        splits, values = [], []
        all_features = np.arange(X.shape[1], dtype=np.int64)

        def grow(indices, depth):
            node = len(splits)
            splits.append((-1, -1, -1, -1))
            response = y[indices]
            if self.n_classes:
                value = np.bincount(response, minlength=self.n_classes) / len(response)
            else:
                value = float(response.mean())
            values.append(value)
            if depth >= self.max_depth or len(indices) < 2 * self.min_samples_leaf:
                return node
            features = all_features
            if self.max_features is not None and self.max_features < len(all_features):
                features = rng.choice(all_features, self.max_features, replace=False)
            feature, threshold = _best_split(X, y, indices, features, self.max_bins,
                                             self.n_classes, self.min_samples_leaf)
            if feature >= 0:
                left = X[indices, feature] <= threshold
                left_node = grow(indices[left], depth + 1)
                right_node = grow(indices[~left], depth + 1)
                splits[node] = (feature, threshold, left_node, right_node)
            return node

        grow(np.arange(len(y), dtype=np.int64) if rows is None else rows, 0)
        self.splits = np.asarray(splits, dtype=np.int64)
        self.values = np.asarray(values, dtype=float)
        return self

    def apply(self, X):
        return _leaf_indices(X, self.splits)

    def predict(self, X):
        return self.values[self.apply(X)]


class _DecisionTree(BaseEstimator):
    def __init__(self, max_depth=7, min_samples_leaf=8, max_bins=48, random_state=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.random_state = random_state

    def _fit(self, X, y, classification):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.binner_ = _Binner(self.max_bins).fit(X)
        n_classes = 0
        if classification:
            self.classes_, y = np.unique(y, return_inverse=True)
            n_classes = len(self.classes_)
        training = self.binner_.transform(X)
        self.tree_ = _HistogramTree(self.max_depth, self.min_samples_leaf,
                                    self.max_bins, n_classes).fit(training, y)
        return self

    def _predict(self, X):
        check_is_fitted(self, 'tree_')
        X = validate_data(self, X, reset=False, dtype=np.float64)
        return self.tree_.predict(self.binner_.transform(X))


class DecisionTreeClassifier(ClassifierMixin, _DecisionTree):
    def fit(self, X, y):
        return self._fit(X, y, classification=True)

    def predict_proba(self, X):
        return self._predict(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class DecisionTreeRegressor(RegressorMixin, _DecisionTree):
    def fit(self, X, y):
        return self._fit(X, y, classification=False)

    def predict(self, X):
        return self._predict(X)


class _RandomForest(BaseEstimator):
    def __init__(self, n_estimators=24, max_depth=9, min_samples_leaf=5,
                 max_features='sqrt', max_samples=0.75, max_bins=48, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.max_bins = max_bins
        self.random_state = random_state

    def _fit(self, X, y, classification):
        X, y = validate_data(self, X, y, dtype=np.float64)
        n_classes = 0
        if classification:
            self.classes_, y = np.unique(y, return_inverse=True)
            n_classes = len(self.classes_)
        self.binner_ = _Binner(self.max_bins).fit(X)
        X = self.binner_.transform(X)
        n_features = X.shape[1]
        features = int(np.sqrt(n_features)) if self.max_features == 'sqrt' else int(n_features * self.max_features)
        features = max(1, features)
        rng = np.random.default_rng(self.random_state)
        n_draws = max(1, round(len(y) * self.max_samples))
        self.trees_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, len(y), size=n_draws, dtype=np.int64)
            tree = _HistogramTree(self.max_depth, self.min_samples_leaf, self.max_bins, n_classes, features)
            self.trees_.append(tree.fit(X, y, rows, rng))
        return self

    def _predict(self, X):
        check_is_fitted(self, 'trees_')
        X = self.binner_.transform(validate_data(self, X, reset=False, dtype=np.float64))
        return np.mean([tree.predict(X) for tree in self.trees_], axis=0)


class RandomForestClassifier(ClassifierMixin, _RandomForest):
    def fit(self, X, y):
        return self._fit(X, y, classification=True)

    def predict_proba(self, X):
        return self._predict(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class RandomForestRegressor(RegressorMixin, _RandomForest):
    def fit(self, X, y):
        return self._fit(X, y, classification=False)

    def predict(self, X):
        return self._predict(X)


class _GradientBoosting(BaseEstimator):
    def __init__(self, n_estimators=30, max_depth=3, min_samples_leaf=15,
                 learning_rate=0.15, max_bins=48, max_features=0.5, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.max_bins = max_bins
        self.max_features = max_features
        self.random_state = random_state

    def _prepare(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.binner_ = _Binner(self.max_bins).fit(X)
        return self.binner_.transform(X), y

    def _tree(self, X, residual):
        features = max(1, int(X.shape[1] * self.max_features))
        return _HistogramTree(self.max_depth, self.min_samples_leaf, self.max_bins,
                              max_features=features).fit(X, residual, rng=self._rng)

    def _prediction_features(self, X):
        check_is_fitted(self, 'stages_')
        return self.binner_.transform(validate_data(self, X, reset=False, dtype=np.float64))


class GradientBoostingClassifier(ClassifierMixin, _GradientBoosting):
    def fit(self, X, y):
        X, y = self._prepare(X, y)
        self._rng = np.random.default_rng(self.random_state)
        self.classes_, labels, counts = np.unique(y, return_inverse=True, return_counts=True)
        n_classes = len(self.classes_)
        self.intercept_ = np.log(counts / len(y))
        logits = np.tile(self.intercept_, (len(y), 1))
        targets = np.eye(n_classes)[labels]
        self.stages_ = []
        for _ in range(self.n_estimators):
            probability = softmax(logits, axis=1)
            residuals = targets - probability
            stage = []
            for k in range(n_classes):
                tree = self._tree(X, residuals[:, k])
                leaves = tree.apply(X)
                numerator = np.bincount(leaves, residuals[:, k], minlength=len(tree.values))
                denominator = np.bincount(leaves, probability[:, k] * (1 - probability[:, k]),
                                          minlength=len(tree.values))
                # Уточняем веса листьев одним шагом Ньютона для multinomial log-loss.
                step = np.divide(numerator * (n_classes - 1) / n_classes, denominator,
                                 out=np.zeros_like(numerator), where=denominator > 1e-10)
                tree.values = np.clip(step, -10, 10)
                logits[:, k] += self.learning_rate * tree.values[leaves]
                stage.append(tree)
            self.stages_.append(stage)
        return self

    def predict_proba(self, X):
        X = self._prediction_features(X)
        logits = np.tile(self.intercept_, (len(X), 1))
        for stage in self.stages_:
            for k, tree in enumerate(stage):
                logits[:, k] += self.learning_rate * tree.predict(X)
        return softmax(logits, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class GradientBoostingRegressor(RegressorMixin, _GradientBoosting):
    def fit(self, X, y):
        X, y = self._prepare(X, y)
        self._rng = np.random.default_rng(self.random_state)
        self.intercept_ = y.mean()
        prediction = np.full(len(y), self.intercept_)
        self.stages_ = []
        for _ in range(self.n_estimators):
            tree = self._tree(X, y - prediction)
            prediction += self.learning_rate * tree.predict(X)
            self.stages_.append(tree)
        return self

    def predict(self, X):
        X = self._prediction_features(X)
        prediction = np.full(len(X), self.intercept_)
        for tree in self.stages_:
            prediction += self.learning_rate * tree.predict(X)
        return prediction
