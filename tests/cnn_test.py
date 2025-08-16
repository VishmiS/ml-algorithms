import numpy as np
from sklearn.datasets import load_digits
from mlab.neural_networks._cnn import CNNClassifier
from mlab.neural_networks.layers import ConvLayer, BatchNormLayer, PoolingLayer, ReLULayer

def build_simple_cnn(input_shape):
    layers = [
        ConvLayer(in_channels=input_shape[-1], out_channels=8, kernel_size=(3, 3), stride=(1, 1), padding='same'),
        BatchNormLayer(num_features=8),
        ReLULayer(),
        PoolingLayer(kernel_size=(2, 2), stride=(2, 2), padding=0),

        ConvLayer(in_channels=8, out_channels=16, kernel_size=(3, 3), stride=(1, 1), padding='same'),
        BatchNormLayer(num_features=16),
        ReLULayer(),
        PoolingLayer(kernel_size=(2, 2), stride=(2, 2), padding=0),
    ]
    return CNNClassifier(layers=layers, lr=0.001, epochs=20, batch_size=32, input_shape=input_shape)

def main():
    digits = load_digits()
    X = digits.images[..., np.newaxis].astype(np.float32) / 16.0  # normalize input
    y = digits.target

    # Split train/test manually
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    cnn = build_simple_cnn(input_shape=X.shape[1:])
    cnn.fit(X_train, y_train)

    test_acc = (cnn.predict(X_test) == y_test).mean()
    print(f"Digits Test Accuracy: {test_acc * 100:.2f}%")

if __name__ == "__main__":
    main()
