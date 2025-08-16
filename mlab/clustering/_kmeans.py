import numpy as np
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed


class KMeans:
    def __init__(
        self,
        n_clusters=3,
        max_iters=100,
        tol=1e-4,
        random_state=None,
        init_method='kmeans++',
        track_history=True,
        use_scipy_dist=False,
        n_init=10,
        early_stopping_patience=5,
        n_jobs=-1,
    ):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.init_method = init_method
        self.track_history = track_history
        self.use_scipy_dist = use_scipy_dist
        self.n_init = n_init
        self.early_stopping_patience = early_stopping_patience
        self.n_jobs = n_jobs

        self.centroids = None
        self.labels_ = None
        self.inertia_ = None

        self.wcss_history = [] if track_history else None
        self.centroid_history = [] if track_history else None
        self.label_history = [] if track_history else None

    def fit(self, X):
        # Convert sparse matrix to dense if needed
        if hasattr(X, "toarray"):
            X = X.toarray()

        X = np.array(X, dtype=np.float32)
        self._validate_params(X)
        rng = np.random.default_rng(self.random_state)

        if np.all(np.linalg.norm(X - X[0], axis=1) == 0):
            unique_point = X[0]
            self.centroids = np.tile(unique_point, (self.n_clusters, 1))
            self.labels_ = np.zeros(X.shape[0], dtype=np.int32)
            self.inertia_ = 0.0
            if self.track_history:
                self._record_history([self.centroids], [self.labels_], [0.0])
            return

        def _single_run(seed):
            rng = np.random.default_rng(seed)
            centroids = self._init_centroids(X, rng)
            return self._run_kmeans_iterations(X, centroids, rng)

        seeds = rng.integers(0, 1e9, size=self.n_init)

        if self.n_init == 1 or len(X) < 10000:
            results = [_single_run(seed) for seed in seeds]
        else:
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(_single_run)(seed) for seed in seeds
            )

        best_result = min(results, key=lambda r: r[1])
        labels, inertia, centroids, wcss_history, centroid_history, label_history = best_result

        self.centroids = centroids
        self.labels_ = labels
        self.inertia_ = inertia

        if self.track_history:
            self._record_history(centroid_history, label_history, wcss_history)

    def _run_kmeans_iterations(self, X, centroids, rng):
        wcss_history = [] if self.track_history else None
        centroid_history = [] if self.track_history else None
        label_history = [] if self.track_history else None

        prev_labels = None
        no_improve_count = 0

        for _ in range(self.max_iters):
            if self.track_history:
                centroid_history.append(centroids.copy())

            labels, distances = self._assign_clusters(X, centroids, return_distances=True)
            wcss = np.sum(distances)

            if self.track_history:
                label_history.append(labels.copy())
                wcss_history.append(wcss)

            new_centroids = np.empty_like(centroids)
            for i in range(self.n_clusters):
                mask = labels == i
                if np.any(mask):
                    new_centroids[i] = X[mask].mean(axis=0)
                else:
                    new_centroids[i] = X[rng.integers(len(X))]

            shift = np.linalg.norm(centroids - new_centroids)
            centroids[:] = new_centroids

            if prev_labels is not None and np.all(prev_labels == labels):
                no_improve_count += 1
                if no_improve_count >= self.early_stopping_patience:
                    break
            else:
                no_improve_count = 0

            if shift < self.tol:
                break

            prev_labels = labels

        return labels, wcss, centroids, wcss_history, centroid_history, label_history

    def _assign_clusters(self, X, centroids=None, return_distances=False):
        if centroids is None:
            centroids = self.centroids

        if self.use_scipy_dist:
            dists = cdist(X, centroids, 'sqeuclidean')
        else:
            X_sq = np.sum(X**2, axis=1, keepdims=True)
            C_sq = np.sum(centroids**2, axis=1)
            dists = X_sq + C_sq - 2 * X @ centroids.T

        labels = np.argmin(dists, axis=1)
        min_distances = dists[np.arange(X.shape[0]), labels]

        return (labels, min_distances) if return_distances else labels

    def _init_centroids(self, X, rng):
        if self.init_method == 'random':
            indices = rng.choice(len(X), self.n_clusters, replace=False)
            return X[indices].copy()
        elif self.init_method == 'kmeans++':
            return self._init_centroids_kmeans_plus_plus(X, rng)
        else:
            raise ValueError(f"Unsupported init_method: {self.init_method}")

    def _init_centroids_kmeans_plus_plus(self, X, rng):
        n_samples, n_features = X.shape
        centroids = np.empty((self.n_clusters, n_features), dtype=X.dtype)
        centroids[0] = X[rng.integers(n_samples)]

        for i in range(1, self.n_clusters):
            X_sq = np.sum(X**2, axis=1)
            C_sq = np.sum(centroids[:i]**2, axis=1)
            dists = X_sq[:, None] + C_sq - 2 * X @ centroids[:i].T
            min_dists = np.min(dists, axis=1)
            probs = min_dists / (np.sum(min_dists) + 1e-8)
            cumulative_probs = np.cumsum(probs)
            r = rng.random()
            next_idx = np.searchsorted(cumulative_probs, r)
            centroids[i] = X[next_idx]

        return centroids

    def _record_history(self, centroids, labels, wcss):
        self.centroid_history = centroids
        self.label_history = labels
        self.wcss_history = wcss

    def predict(self, X):
        # Convert sparse matrix to dense if needed
        if hasattr(X, "toarray"):
            X = X.toarray()

        X = np.array(X, dtype=np.float32)
        return self._assign_clusters(X)

    def score(self, X):
        if self.inertia_ is None:
            self.fit(X)
        return -self.inertia_

    def _validate_params(self, X):
        if not isinstance(self.n_clusters, int) or self.n_clusters <= 0:
            raise ValueError("n_clusters must be a positive integer.")
        if not isinstance(self.max_iters, int) or self.max_iters <= 0:
            raise ValueError("max_iters must be a positive integer.")
        if not isinstance(self.tol, (float, int)) or self.tol < 0:
            raise ValueError("tol must be a non-negative float.")
        if self.init_method not in ('random', 'kmeans++'):
            raise ValueError("init_method must be 'random' or 'kmeans++'.")
        if not isinstance(X, np.ndarray):
            raise ValueError("Input data X must be a NumPy array.")
        if X.ndim != 2:
            raise ValueError("Input data X must be a 2D array.")
        if X.shape[0] < self.n_clusters:
            raise ValueError("Number of samples must be at least equal to n_clusters.")

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_
