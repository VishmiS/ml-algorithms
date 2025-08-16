from .layers import ModularLinearLayer, TanhLayer, SigmoidLayer, ReLULayer, SoftmaxLayer, BatchNormLayer, LeakyReLULayer
from .losses import mse_loss, mse_loss_derivative
from .optimizers import SGD, Adam
import numpy as np


class StepLRScheduler:
    def __init__(self, initial_lr, step_size=10, gamma=0.1):
        self.initial_lr = initial_lr
        self.step_size = step_size
        self.gamma = gamma
        self.current_lr = initial_lr

    def step(self, epoch):
        if epoch % self.step_size == 0 and epoch != 0:
            self.current_lr *= self.gamma
        return self.current_lr


class DropoutLayer:
    def __init__(self, rate=0.5, rng=None):
        self.rate = rate
        self.scale = 1.0 / (1 - rate)
        self.rng = rng or np.random.default_rng()
        self.mask = None

    def __call__(self, x):
        self.mask = (self.rng.random(x.shape) > self.rate).astype(x.dtype)
        return x * self.mask * self.scale

    def backward(self, grad_output):
        return grad_output * self.mask * self.scale


def huber_loss(y_pred, y_true, delta=1.0):
    error = y_true - y_pred
    abs_err = np.abs(error)
    is_small = abs_err <= delta
    squared_loss = 0.5 * (error ** 2)
    linear_loss = delta * (abs_err - 0.5 * delta)
    return np.where(is_small, squared_loss, linear_loss).mean()


def huber_loss_derivative(y_pred, y_true, delta=1.0):
    error = y_pred - y_true  # not y_true - y_pred
    grad = np.where(np.abs(error) <= delta, error, delta * np.sign(error))
    return grad / y_true.shape[0]


class MLPRegressor:
    def __init__(self, hidden_layer_sizes=(10,), lr=0.01, epochs=50,
                 random_state=None, alpha=0.0, activation="relu", loss="mse",
                 dropout_rate=0.0, use_dropout=False, optimizer_name="adam",
                 batch_size=32, tolerance=1e-6, early_stopping=False, lr_scheduler=None, lr_scheduler_params=None,):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.lr = lr
        self.epochs = epochs
        self.alpha = alpha
        self.random_state = random_state
        self.activation = activation
        self.loss = loss
        self.dropout_rate = dropout_rate
        self.use_dropout = use_dropout
        self.batch_size = batch_size
        self.tolerance = tolerance
        self.early_stopping = early_stopping
        self._rng = np.random.default_rng(random_state)
        optimizer_class = {"adam": Adam, "sgd": SGD}.get(optimizer_name.lower(), SGD)
        self.optimizer = optimizer_class(lr=self.lr)

        if lr_scheduler is not None:
            self.scheduler = lr_scheduler(self.lr, **(lr_scheduler_params or {}))
        else:
            self.scheduler = None

        self.layers_ = []

    def _get_activation_layer(self):
        if self.activation == "tanh":
            return TanhLayer()
        elif self.activation == "relu":
            return ReLULayer()
        elif self.activation == "sigmoid":
            return SigmoidLayer()
        elif self.activation == "leaky_relu":
            return LeakyReLULayer()
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

    def _build_network(self, input_size, output_size):
        self.layers_ = []
        layer_sizes = [input_size] + list(self.hidden_layer_sizes) + [output_size]

        for i in range(len(layer_sizes) - 1):
            self.layers_.append(ModularLinearLayer(layer_sizes[i], layer_sizes[i + 1], rng=self._rng))
            if i < len(layer_sizes) - 2:
                self.layers_.append(BatchNormLayer(layer_sizes[i + 1]))
                self.layers_.append(self._get_activation_layer())
                if self.use_dropout and self.dropout_rate > 0.0:
                    self.layers_.append(DropoutLayer(rate=self.dropout_rate, rng=self._rng))

    def fit(self, X, y, verbose=False):
        # Simple normalization
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0) + 1e-8
        X = ((X - self.X_mean) / self.X_std).astype(np.float64)

        self.y_mean = y.mean(axis=0)
        self.y_std = y.std(axis=0) + 1e-8
        y = (y - self.y_mean) / self.y_std

        y = y.astype(np.float64)
        output_size = y.shape[1] if y.ndim > 1 else 1
        y = y.reshape(-1, output_size)

        self._build_network(X.shape[1], output_size)

        prev_loss = float("inf")

        for epoch in range(self.epochs):
            if self.scheduler is not None:
                new_lr = self.scheduler.step(epoch)
                self.optimizer.lr = new_lr

            self._set_training_mode(training=True)

            epoch_loss = 0.0

            indices = self._rng.permutation(X.shape[0])
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            num_batches = (X.shape[0] + self.batch_size - 1) // self.batch_size  # <--- Add this line

            for start in range(0, X.shape[0], self.batch_size):
                end = min(start + self.batch_size, X.shape[0])
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Forward pass
                out = X_batch
                for layer in self.layers_:
                    out = layer(out)

                # Loss and gradient
                if self.loss == "huber":
                    loss = huber_loss(out, y_batch)
                    grad = huber_loss_derivative(out, y_batch)
                else:
                    loss = mse_loss(out, y_batch)
                    grad = mse_loss_derivative(out, y_batch)

                epoch_loss += loss

                # Backward pass
                for layer in reversed(self.layers_):
                    if isinstance(layer, ModularLinearLayer):
                        grad = layer.backward(grad, alpha=self.alpha)
                    else:
                        grad = layer.backward(grad)

                # Optimizer update
                self.optimizer.step(self.layers_)

            avg_epoch_loss = epoch_loss / num_batches

            if verbose and (epoch % 10 == 0 or epoch == self.epochs - 1):
                print(f"Epoch {epoch + 1}/{self.epochs} | Loss: {avg_epoch_loss:.6f}")

            # Early stopping
            if self.early_stopping:
                if abs(prev_loss - avg_epoch_loss) < self.tolerance:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break
            prev_loss = avg_epoch_loss

        return self

    def predict(self, X):
        self._set_training_mode(training=False)
        X = ((X - self.X_mean) / self.X_std).astype(np.float64)
        out = X
        for layer in self.layers_:
            out = layer(out)

        y_pred = out * self.y_std + self.y_mean

        return y_pred

    def _set_training_mode(self, training=True):
        for layer in self.layers_:
            if hasattr(layer, 'train') and hasattr(layer, 'eval'):
                if training:
                    layer.train()
                else:
                    layer.eval()
