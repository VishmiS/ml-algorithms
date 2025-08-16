import numpy as np
from mlab.base import BaseRegressor


class LinearRegression(BaseRegressor):

    # Linear regression using the normal equation.
    def __init__(self):
        self.weight = None

    def fit(self, X, y):
        x_expand = np.concatenate((np.ones((X.shape[0], 1)), np.ndarray(X)), axis=1)
        x_expand_T = x_expand.T
        self.weight = np.linalg.inv(x_expand_T @ x_expand) @ x_expand_T @ y

    def predict(self, X):
        feature_expand = np.concatenate((np.ones((X.shape[0], 1)), np.ndarray(X)), axis=1)
        return feature_expand @ self.weight


class SGDRegression(BaseRegressor):

    def __init__(self, lr: float = 0.01, epochs: int = 100, batch_size: int = 32, verbose: bool = False):
        self.w_ = None  # feature weights
        self.w0_ = 0.0  # bias
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.verbose = verbose

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Add a bias (intercept) column of 1s to the features
        x_expand = np.concatenate((np.ones((X.shape[0], 1)), np.ndarray(X)), axis=1)
        y = y.reshape(-1, 1)   # Used to ensure y is a column vector
        num_samples = x_expand.shape[0]
        # Calculate the number of mini-batches per epoch
        num_batches = int(np.ceil(num_samples / self.batch_size))

        # Initialize weights (including for bias); shape = (number of features + 1, 1)
        W = np.ones((x_expand.shape[1], 1))

        for epoch in range(self.epochs):
            # Shuffle data each epoch
            indices = np.random.permutation(num_samples)
            x_expand_shuffled = x_expand[indices]
            y_shuffled = y[indices]

            # Iterate over mini-batches
            for batch_num in range(num_batches):
                # Calculate batch start and end
                start = batch_num * self.batch_size
                end = min((batch_num + 1) * self.batch_size, num_samples)

                # Slice the batch from the data
                x_batch = x_expand_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Make predictions
                y_hat = x_batch @ W
                error = y_hat - y_batch

                # Compute gradient and update weights
                gradient = (2 / x_batch.shape[0]) * (x_batch.T @ error)
                W -= self.lr * gradient

            # After each epoch, compute MSE
            y_pred_epoch = x_expand @ W
            mse = np.mean((y_pred_epoch - y.reshape(-1, 1)) ** 2)
            if self.verbose:
                print(f"Epoch {epoch + 1}/{self.epochs}, MSE: {mse:.4f}")

        # Store the final weights after training
        self.w0_ = W[0]
        self.w_ = W[1:]

    def predict(self, X: np.ndarray) -> np.ndarray:
        x_expand = np.concatenate((np.ones((X.shape[0], 1)), np.ndarray(X)), axis=1)
        W_full = np.vstack((self.w0_, self.w_))
        return x_expand @ W_full