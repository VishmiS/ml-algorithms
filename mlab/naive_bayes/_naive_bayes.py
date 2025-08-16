import numpy as np

class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.classes_ = None

    def fit(self, X, y):
        if X.size == 0 or y.size == 0:
            raise ValueError("Input data X and y cannot be empty.")
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        class_count = np.zeros(n_classes, dtype=np.float64)
        feature_count = np.zeros((n_classes, n_features), dtype=np.float64)

        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            class_count[idx] = X_c.shape[0]
            feature_count[idx, :] = X_c.sum(axis=0)

        total_samples = np.sum(class_count)
        self.class_log_prior_ = np.log(class_count / total_samples)

        smoothed_fc = feature_count + self.alpha
        smoothed_feature_sum = smoothed_fc.sum(axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed_fc / smoothed_feature_sum)

    def predict_log_proba(self, X):
        if X.size == 0:
            raise ValueError("Input data X cannot be empty.")
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_proba(self, X):
        if X.size == 0:
            raise ValueError("Input data X cannot be empty.")
        log_probs = self.predict_log_proba(X)
        max_log_probs = np.max(log_probs, axis=1, keepdims=True)
        stable_log_probs = log_probs - max_log_probs
        probs = np.exp(stable_log_probs)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def predict(self, X):
        if X.size == 0:
            raise ValueError("Input data X cannot be empty.")
        log_probs = self.predict_log_proba(X)
        return np.argmax(log_probs, axis=1)


class GaussianNB:
    def __init__(self):
        self.classes_ = None
        self.class_log_prior_ = None
        self.theta_ = None  # Means
        self.sigma_ = None  # Variances

    def fit(self, X, y):
        if X.size == 0 or y.size == 0:
            raise ValueError("Input data X and y cannot be empty.")
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.theta_ = np.zeros((n_classes, n_features))
        self.sigma_ = np.zeros((n_classes, n_features))
        self.class_log_prior_ = np.zeros(n_classes)

        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.theta_[idx, :] = X_c.mean(axis=0)
            self.sigma_[idx, :] = X_c.var(axis=0)
            self.class_log_prior_[idx] = np.log(X_c.shape[0] / X.shape[0])

    def predict_log_proba(self, X):
        if X.size == 0:
            raise ValueError("Input data X cannot be empty.")
        epsilon = 1e-9  # numerical stability
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        var = self.sigma_ + epsilon
        log_prob = np.zeros((n_samples, n_classes))

        for idx in range(n_classes):
            mean = self.theta_[idx]
            variance = var[idx]

            term1 = -0.5 * np.sum(np.log(2 * np.pi * variance))
            term2 = -0.5 * np.sum(((X - mean) ** 2) / variance, axis=1)
            log_prob[:, idx] = self.class_log_prior_[idx] + term1 + term2

        return log_prob

    def predict_proba(self, X):
        if X.size == 0:
            raise ValueError("Input data X cannot be empty.")
        log_probs = self.predict_log_proba(X)
        max_log_probs = np.max(log_probs, axis=1, keepdims=True)
        stable_log_probs = log_probs - max_log_probs
        probs = np.exp(stable_log_probs)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def predict(self, X):
        if X.size == 0:
            raise ValueError("Input data X cannot be empty.")
        log_probs = self.predict_log_proba(X)
        return np.argmax(log_probs, axis=1)
