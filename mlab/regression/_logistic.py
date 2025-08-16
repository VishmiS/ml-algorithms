import numpy as np
from mlab.base import BaseClassifier
from typing import Optional


class _LogRegMixin:
    w: Optional[np.ndarray] = None
    b: Optional[float] = None

    @staticmethod
    def _cross_entropy(h: np.ndarray,
                       y: np.ndarray,
                       w: np.ndarray,
                       reg_lambda: float,
                       sample_weight: Optional[np.ndarray] = None,
                       eps: float = 1e-15) -> float:
        m = len(y)
        if sample_weight is None:
            sample_weight = np.ones_like(y)

        loss = (-1 / m) * np.sum(
            sample_weight * (y * np.log(h + eps) + (1 - y) * np.log(1 - h + eps))
        )
        if reg_lambda > 0:
            loss += (reg_lambda / (2 * m)) * np.sum(w ** 2)
        return float(loss)


#  1) LogisticRegression = BATCH gradient descent
class LogisticRegression(_LogRegMixin, BaseClassifier):
    """
    Batch logistic regression with L2 regularization and class weighting.
    """
    def __init__(self,
                 learning_rate: float = 0.1,
                 max_iter: int = 1000,
                 tol: float = 1e-6,
                 reg_lambda: float = 0.1,
                 verbose: bool = False):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.reg_lambda = reg_lambda
        self.verbose = verbose
        self.w = None
        self.b = None
        self.cost_history: list[float] = []

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        X = X.astype(float)
        y = y.reshape(-1, 1).astype(float)
        m, n = X.shape


        # Calculate class weights
        pos_weight = m / (2 * np.sum(y == 1))
        neg_weight = m / (2 * np.sum(y == 0))
        sample_weight = np.where(y == 1, pos_weight, neg_weight).reshape(-1, 1)

        self.w = np.zeros((n, 1))
        self.b = 0.0
        self.cost_history.clear()

        for it in range(1, self.max_iter + 1):
            h = self.sigmoid(X @ self.w + self.b)
            # Use sample_weight in cost
            cost = self._cross_entropy(h, y, self.w, self.reg_lambda, sample_weight=sample_weight)
            self.cost_history.append(cost)

            if it > 1 and abs(self.cost_history[-2] - cost) < self.tol:
                if self.verbose:
                    print(f"Converged at iter {it}")
                break

            # Batch gradient descent updates only(changed to include sample weights)
            dw = (1 / m) * (X.T @ (sample_weight * (h - y)))
            db = float((1 / m) * np.sum(sample_weight * (h - y)))

            if self.reg_lambda > 0:
                dw += (self.reg_lambda / m) * self.w

            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            if self.verbose and it % 100 == 0:
                print(f"iter {it:4d} | cost {cost:.4f}")

        self.w = self.w.flatten()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.sigmoid(X @ self.w + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


# SGD / mini‑batch
class SGDLogisticRegression(_LogRegMixin, BaseClassifier):
    """
    Stochastic/mini-batch logistic regression with L2 regularization.
    """
    def __init__(self,
                 learning_rate: float = 0.01,
                 max_epochs: int = 50,
                 batch_size: int = 1,  # 1 = pure SGD
                 tol: float = 1e-4,
                 reg_lambda: float = 0.1,
                 shuffle: bool = True,
                 verbose: bool = False):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.tol = tol
        self.reg_lambda = reg_lambda
        self.shuffle = shuffle
        self.verbose = verbose
        self.w = None
        self.b = None
        self.cost_history: list[float] = []

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SGDLogisticRegression":
        X = X.astype(float)
        y = y.reshape(-1, 1).astype(float)
        m, n = X.shape

        # Calculate class weights
        pos_weight = m / (2 * np.sum(y == 1))
        neg_weight = m / (2 * np.sum(y == 0))
        sample_weight = np.where(y == 1, pos_weight, neg_weight).reshape(-1, 1)

        self.w = np.zeros((n, 1))
        self.b = 0.0
        self.cost_history.clear()

        idx = np.arange(m)

        for epoch in range(1, self.max_epochs + 1):
            if self.shuffle:
                np.random.shuffle(idx)

            for start in range(0, m, self.batch_size):
                end = start + self.batch_size
                batch_idx = idx[start:end]

                Xb = X[batch_idx]
                yb = y[batch_idx]
                swb = sample_weight[batch_idx] # the sample weight for the current batch

                # forward
                h = self.sigmoid(Xb @ self.w + self.b)

                # gradients (included swb to improve sample weight balance)
                dw = (Xb.T @ (swb * (h - yb))) / len(yb)
                db = float(np.sum(swb * (h - yb)) / len(yb))

                if self.reg_lambda > 0:
                    dw += (self.reg_lambda / m) * self.w

                # parameter update
                self.w -= self.learning_rate * dw
                self.b -= self.learning_rate * db

            # full‑data cost for diagnostics
            h_full = self.sigmoid(X @ self.w + self.b)
            cost = self._cross_entropy(h_full, y, self.w, self.reg_lambda, sample_weight=sample_weight)   # added sample weight
            self.cost_history.append(cost)

            if epoch > 1 and abs(self.cost_history[-2] - cost) < self.tol:
                if self.verbose:
                    print(f"Converged at epoch {epoch}")
                break

            if self.verbose:
                print(f"epoch {epoch:3d} | cost {cost:.4f}")

        self.w = self.w.flatten()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.sigmoid(X @ self.w + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)
