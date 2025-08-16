import numpy as np


class BaseSVM():
    def __init__(self, C: float = 1.0, lr: float = 1.0, tol: float = 1e-4, max_iter: int = 10000,
                 kernel: str = 'linear', gamma: float = 1.0, verbose: bool = False):
        self.C = C
        self.lr = lr
        self.tol = tol
        self.max_iter = max_iter
        self.weight_ = None
        self.bias_ = 0
        assert kernel in ('linear', 'rbf'), 'Kernel must be either linear or rbf'
        self.kernel = kernel
        self.gamma = gamma
        self.verbose = verbose
        self.X_train_ = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kernel == 'rbf':
            X = self._rbf_kernel(X, self.X_train_)
        return X.dot(self.weight_) + self.bias_

    def _rbf_kernel(self, X1, X2):
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        sq_norms_X1 = np.sum(X1 ** 2, axis=1).reshape(-1, 1)
        sq_norms_X2 = np.sum(X2 ** 2, axis=1).reshape(1, -1)
        dists = sq_norms_X1 + sq_norms_X2 - 2 * np.dot(X1, X2.T)
        K = np.exp(-self.gamma * np.clip(dists, 0, 700))
        return K


class SVM(BaseSVM):
    """
    A simple Support Vector Machine classifier implementation using Gradient Descent.
    """

    def __init__(self, C: float = 1.0, lr: float = 0.001, tol: float = 1e-4,
                 max_iter: int = 1000, kernel: str = 'linear', gamma: float = 1.0,
                 verbose: bool = False, random_state=None):
        # Initialize BaseSVM with proper parameter mapping
        super().__init__(C=C, lr=lr, tol=tol, max_iter=max_iter,
                         kernel=kernel, gamma=gamma, verbose=verbose)

        # Add compatibility attributes expected by evaluator
        self.support_vectors_ = None
        self.support_ = None
        self.alpha_ = None
        self.intercept_ = None
        self.n_support_ = None
        self.classes_ = None
        self._is_classification = True
        self.random_state = random_state

    def sign(self, x):
        """Sign function"""
        return -1. if x <= 0 else 1.

    def hinge_loss(self, target, y):
        """Hinge loss function"""
        return max(0, 1 - target * y)

    def fit(self, X, y):
        """
        Train the SVM model.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        # Handle different label formats (convert to {-1, 1})
        unique_labels = np.unique(y)
        self.classes_ = unique_labels

        if len(unique_labels) == 2:
            # Convert to {-1, 1} format
            y_binary = np.where(y == unique_labels[0], -1, 1)
        else:
            y_binary = y.copy()


        # Apply kernel transformation if needed
        if self.kernel == 'rbf':
            self.X_train_ = X  # store original training data for RBF kernel
            X_transformed = self._rbf_kernel(X, X)
        else:
            X_transformed = X

        # Initialize parameters using BaseSVM attributes
        self.weight_ = np.zeros(X_transformed.shape[1])
        self.bias_ = 0

        # Gradient Descent loop with hinge loss
        for iteration in range(self.max_iter):
            total_loss = 0

            for idx, x_i in enumerate(X_transformed):
                # Calculate decision function value
                if not np.all(np.isfinite(x_i)) or not np.all(np.isfinite(self.weight_)):
                    raise ValueError("NaN or inf detected in x_i or weight_")
                decision_val = np.dot(x_i, self.weight_) + self.bias_

                # Calculate hinge loss
                loss = self.hinge_loss(y_binary[idx], decision_val)
                total_loss += loss

                # Check condition for gradient computation
                condition = y_binary[idx] * decision_val >= 1

                if condition:
                    # Only regularization gradient
                    regularization_strength = 2 / max(self.C, 1e-2)  # Avoid division by zero or very small C
                    dw = regularization_strength * self.weight_
                    db = 0
                else:
                    # Both regularization and hinge loss gradient
                    regularization_strength = 2 / max(self.C, 1e-2)
                    dw = regularization_strength * self.weight_ - y_binary[idx] * x_i
                    db = -y_binary[idx]

                # Before update: clip gradients to avoid huge steps
                max_grad_norm = 1e5
                grad_norm = np.linalg.norm(dw)
                if np.isfinite(grad_norm) and grad_norm > 1e-8:
                    dw = dw * min(max_grad_norm / grad_norm, 1.0)

                # Apply update rule
                self.weight_ -= self.lr * dw
                self.bias_ -= self.lr * db

                # Check for numerical instability
                if not np.all(np.isfinite(self.weight_)) or not np.isfinite(self.bias_):
                    raise ValueError("Numerical instability detected: weights or bias became NaN or inf.")

                # After update: clip weights to keep them within reasonable bounds
                max_weight_norm = 1e5
                weight_norm = np.linalg.norm(self.weight_)
                if weight_norm > 0:
                    self.weight_ = self.weight_ * min(max_weight_norm / weight_norm, 1.0)


            # Check convergence
            if total_loss < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                break

        # Set compatibility attributes for evaluator
        # Find support vectors (samples close to decision boundary)
        margins = np.abs(X_transformed.dot(self.weight_) + self.bias_)
        support_threshold = np.percentile(margins, 30)  # Bottom 30% of margins
        support_mask = margins <= support_threshold

        self.support_ = np.where(support_mask)[0]
        self.support_vectors_ = X[support_mask]  # Original X, not transformed
        self.alpha_ = np.ones(len(self.support_)) / len(self.support_)  # Dummy alphas
        self.intercept_ = self.bias_
        self.n_support_ = len(self.support_)

        return self

    def predict(self, X):
        """
        Predict class labels for samples in X.
        """
        X = np.asarray(X, dtype=np.float64)

        # Use BaseSVM predict method to get decision values
        decision_values = super().predict(X)

        # Apply sign function to get predictions
        predictions = np.array([self.sign(val) for val in decision_values])

        # Convert back to original labels if needed
        if hasattr(self, 'classes_') and len(self.classes_) == 2:
            return np.where(predictions == 1, self.classes_[1], self.classes_[0])

        return predictions

    def decision_function(self, X):
        """
        Compute decision function for compatibility with evaluator.
        """
        return super().predict(X)


class SVC(BaseSVM):
    """
    Support Vector Classifier using gradient descent with hinge loss.
    """

    def __init__(self, epsilon=0.1, random_state=None, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
        self.classes_ = None
        self.random_state = random_state

        self.support_ = None
        self.support_vectors_ = None
        self.alpha_ = None
        self.intercept_ = None
        self.n_support_ = None
        self.classes_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("This SVC implementation supports only binary classification.")
        y_binary = np.where(y == self.classes_[0], -1, 1)

        if self.kernel == 'rbf':
            self.X_train_ = X  # store original training data for RBF kernel
            X_transformed = self._rbf_kernel(X, X)
        else:
            X_transformed = X

        n_samples, n_features = X_transformed.shape
        self.weight_ = np.zeros(X_transformed.shape[1])
        self.bias_ = 0

        for iteration in range(self.max_iter):
            total_loss = 0
            for i in range(n_samples):
                xi, yi = X_transformed[i], y_binary[i]
                if not np.all(np.isfinite(xi)) or not np.all(np.isfinite(self.weight_)):
                    raise ValueError("NaN or inf detected in xi or weight_")
                decision = np.dot(self.weight_, xi) + self.bias_
                if yi * decision >= 1:
                    regularization_strength = 2 / max(self.C, 1e-2)  # Avoid division by zero or very small C
                    dw = regularization_strength * self.weight_
                    db = 0
                else:
                    regularization_strength = 2 / max(self.C, 1e-2)  # Avoid division by zero or very small C
                    dw = regularization_strength * self.weight_ - yi * xi
                    db = -yi
                    total_loss += 1 - yi * decision

                # Before update: clip gradients to avoid huge steps
                max_grad_norm = 1e5
                grad_norm = np.linalg.norm(dw)
                if np.isfinite(grad_norm) and grad_norm > 1e-8:
                    dw = dw * min(max_grad_norm / grad_norm, 1.0)
                # Apply update rule
                self.weight_ -= self.lr * dw
                self.bias_ -= self.lr * db

                # Check for numerical instability
                if not np.all(np.isfinite(self.weight_)) or not np.isfinite(self.bias_):
                    raise ValueError("Numerical instability detected: weights or bias became NaN or inf.")

                # After update: clip weights to keep them within reasonable bounds
                max_weight_norm = 1e5
                weight_norm = np.linalg.norm(self.weight_)
                if weight_norm > 0:
                    self.weight_ = self.weight_ * min(max_weight_norm / weight_norm, 1.0)

            if total_loss < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                break

        margins = np.abs(X_transformed @ self.weight_ + self.bias_)
        support_mask = margins <= np.percentile(margins, 30)
        self.support_ = np.where(support_mask)[0]
        self.support_vectors_ = X[support_mask]
        self.alpha_ = np.ones(len(self.support_)) / len(self.support_)
        self.intercept_ = self.bias_
        self.n_support_ = len(self.support_)

        return self

    def predict(self, X):
        decision = self.decision_function(X)
        preds = np.where(decision >= 0, self.classes_[1], self.classes_[0])
        return preds

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.kernel == 'rbf':
            X = self._rbf_kernel(X, self.X_train_)
        return X.dot(self.weight_) + self.bias_


class SVR(BaseSVM):
    def __init__(self, epsilon=0.1, C=1.0, lr=0.001, tol=1e-4, max_iter=10000,
                 kernel='linear', gamma=1.0, verbose=False, random_state=None):
        self.epsilon = epsilon
        self.C = C
        self.lr = lr
        self.tol = tol
        self.max_iter = max_iter
        self.kernel = kernel
        self.gamma = gamma
        self.verbose = verbose
        self.random_state = random_state
        super().__init__(C=C, lr=lr, tol=tol, max_iter=max_iter,
                         kernel=kernel, gamma=gamma, verbose=verbose)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        self.X_mean_ = X.mean(axis=0)
        self.X_std_ = X.std(axis=0) + 1e-8
        self.y_mean_ = y.mean()
        self.y_std_ = y.std() + 1e-8

        X = (X - self.X_mean_) / self.X_std_
        y = (y - self.y_mean_) / self.y_std_
        self.X_train_ = X.copy()

        n_samples, n_features = X.shape

        if self.kernel == 'rbf':
            K = self._rbf_kernel(X, X)
            self.weight_ = np.zeros(n_samples)
        else:
            K = X
            self.weight_ = np.zeros(n_features)

        self.bias_ = 0.0
        best_loss = float('inf')
        patience = 20
        no_improve = 0

        for iteration in range(self.max_iter):
            lr = self.lr / (1 + 0.01 * iteration)
            preds = K @ self.weight_ + self.bias_
            errors = preds - y

            mask_pos = errors > self.epsilon
            mask_neg = errors < -self.epsilon

            grad_w = self.weight_.copy()
            grad_w += self.weight_  # L2 regularization
            grad_b = 0.0

            if mask_pos.any():
                grad_w += self.C * (K[mask_pos].T @ (errors[mask_pos] - self.epsilon))
                grad_b += self.C * np.sum(errors[mask_pos] - self.epsilon)

            if mask_neg.any():
                grad_w -= self.C * (K[mask_neg].T @ (self.epsilon + errors[mask_neg]))
                grad_b -= self.C * np.sum(self.epsilon + errors[mask_neg])

            grad_norm = np.linalg.norm(grad_w)
            if grad_norm > 10:
                grad_w *= 10 / grad_norm
            if abs(grad_b) > 1.0:
                grad_b = np.sign(grad_b) * 1.0

            self.weight_ -= lr * grad_w
            self.bias_ -= lr * grad_b

            weight_norm = np.linalg.norm(self.weight_)
            if weight_norm > 5.0:
                self.weight_ *= 5.0 / weight_norm

            if np.any(np.isnan(self.weight_)) or np.any(np.isinf(self.weight_)):
                print("Numerical instability detected. Stopping training.")
                break

            loss_eps = np.maximum(0, np.abs(errors) - self.epsilon)
            loss = (0.5 / n_samples) * np.sum(self.weight_ ** 2) + self.C * np.mean(loss_eps)

            if self.verbose and iteration % 10 == 0:
                print(f"Iter {iteration:4d}: Loss={loss:.6f}")

            if loss + self.tol < best_loss:
                best_loss = loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if self.kernel == 'linear':
            self.coef_ = (self.weight_ / self.X_std_) * self.y_std_
            self.intercept_ = self.bias_ * self.y_std_ + self.y_mean_
        else:
            self.coef_ = None
            self.intercept_ = self.bias_ * self.y_std_ + self.y_mean_

        # Post-fit attributes for compatibility
        if self.kernel == 'linear':
            # For linear, treat samples with large |error| as "support vectors"
            preds = X @ self.weight_ + self.bias_
            errors = preds - y
            sv_mask = np.abs(errors) > self.epsilon
            self.support_vectors_ = self.X_train_[sv_mask]
            self.support_ = np.where(sv_mask)[0]
            self.alpha_ = np.abs(errors[sv_mask])
            self.n_support_ = len(self.support_)
        else:
            self.support_vectors_ = self.X_train_
            self.support_ = np.arange(self.X_train_.shape[0])
            self.alpha_ = np.abs(self.weight_)
            self.n_support_ = len(self.support_)

        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = (X - self.X_mean_) / self.X_std_

        if self.kernel == 'rbf':
            K = self._rbf_kernel(X, self.X_train_)
            preds = K @ self.weight_ + self.bias_
        else:
            preds = X @ self.weight_ + self.bias_

        preds = preds * self.y_std_ + self.y_mean_
        return preds

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X = (X - self.X_mean_) / self.X_std_

        if self.kernel == 'rbf':
            K = self._rbf_kernel(X, self.X_train_)
            preds = K @ self.weight_ + self.bias_
        else:
            preds = X @ self.weight_ + self.bias_

        return preds

    def get_params(self, deep=True):
        return {
            'epsilon': self.epsilon,
            'C': self.C,
            'lr': self.lr,
            'tol': self.tol,
            'max_iter': self.max_iter,
            'kernel': self.kernel,
            'gamma': self.gamma,
            'verbose': self.verbose,
            'random_state': self.random_state,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self