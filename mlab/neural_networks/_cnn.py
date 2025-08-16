import numpy as np
from typing import List, Optional, Union
from .layers import ModularLinearLayer, SoftmaxLayer
from .optimizers import SGD, Adam


class CNNClassifier:
    def __init__(
            self,
            layers: List,
            lr: float = 0.01,
            epochs: int = 50,
            batch_size: int = 32,
            input_shape: tuple = (28, 28, 1),
            optimizer: Optional[Union[SGD, Adam]] = None,
            alpha: float = 0.0001,
            normalize: bool = True,
            use_softmax: bool = True,
            early_stopping: bool = False,
            patience: int = 5,
            verbose: bool = True,
            random_state: Optional[int] = None,
    ):
        self.layers = layers
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.input_shape = input_shape
        self.optimizer = optimizer or Adam(lr)
        self.alpha = alpha
        self.normalize = normalize
        self.use_softmax = use_softmax
        self.early_stopping = early_stopping
        self.patience = patience
        self.verbose = verbose
        self.random_state = random_state or 42
        self.rng_ = np.random.RandomState(self.random_state)

    def _initialize_output_layers(self, X, y):
        sample_output = self._forward_features(X[:1])
        flattened_dim = np.prod(sample_output.shape[1:])
        n_classes = len(np.unique(y))

        self.out_layer_ = ModularLinearLayer(
            in_features=flattened_dim,
            out_features=n_classes,
            rng=self.rng_,
        )
        self.softmax_layer_ = SoftmaxLayer() if self.use_softmax else None

        # Track all trainable layers consistently
        self.trainable_layers = [
            layer for layer in self.layers + [self.out_layer_]
            if hasattr(layer, "weight")
        ]

    def fit(self, X: np.ndarray, y: np.ndarray):
        if self.normalize:
            X = X.astype(np.float32) / 255.0

        self._initialize_output_layers(X, y)

        best_loss = np.inf
        patience_counter = 0
        initial_lr = self.lr
        decay = 0.95

        for epoch in range(self.epochs):
            indices = self.rng_.permutation(len(X))
            X, y = X[indices], y[indices]

            total_loss = 0.0
            for start in range(0, len(X), self.batch_size):
                X_batch = X[start: start + self.batch_size]
                y_batch = y[start: start + self.batch_size]
                batch_loss = self._train_batch(X_batch, y_batch)
                total_loss += batch_loss

            # Adjust LR
            if hasattr(self.optimizer, "lr"):
                self.optimizer.lr = initial_lr * (decay ** (epoch + 1))

            avg_loss = total_loss / (len(X) / self.batch_size)
            if self.verbose:
                print(f"Epoch {epoch + 1}/{self.epochs} - Loss: {avg_loss:.4f} - LR: {self.optimizer.lr:.6f}")

            # Early stopping
            if self.early_stopping:
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        if self.verbose:
                            print("Early stopping triggered.")
                        break
        return self

    def _train_batch(self, inputs: np.ndarray, targets: np.ndarray) -> float:
        features = self._forward_features(inputs)
        flat_features = features.reshape((inputs.shape[0], -1))

        logits = self.out_layer_.forward(flat_features)
        probs = self.softmax_layer_.forward(logits) if self.softmax_layer_ else logits

        data_loss, l2_loss = self._calculate_loss(probs, targets)
        total_loss = data_loss + l2_loss

        # Backprop
        grad = (probs - np.eye(probs.shape[1])[targets]) / targets.shape[0]
        grad = self.out_layer_.backward(grad, self.alpha)
        grad = grad.reshape(inputs.shape[0], *features.shape[1:])

        for layer in reversed(self.layers):
            grad = layer.backward(grad)

        self.optimizer.step(self.trainable_layers)
        return total_loss

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.normalize:
            X = X.astype(np.float32) / 255.0
        logits = self._forward(X)
        return np.argmax(logits, axis=-1)

    def _forward_features(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer(out)
        return out

    def _forward(self, X: np.ndarray) -> np.ndarray:
        out = self._forward_features(X)
        out = out.reshape((X.shape[0], -1))
        out = self.out_layer_.forward(out)
        if self.softmax_layer_:
            out = self.softmax_layer_.forward(out)
        return out

    def _calculate_loss(self, logits: np.ndarray, targets: np.ndarray) -> tuple:
        logits = np.clip(logits, 1e-8, 1.0)
        batch_size = logits.shape[0]
        data_loss = -np.mean(np.log(logits[np.arange(batch_size), targets]))

        l2_loss = 0.5 * self.alpha * sum(
            np.sum(getattr(layer, "weight") ** 2)
            for layer in self.trainable_layers if hasattr(layer, "weight")
        )
        return data_loss, l2_loss
