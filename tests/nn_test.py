import numpy as np
from sklearn.preprocessing import StandardScaler
from mlab.neural_networks._mlp import MLPRegressor  # adjust to your actual module path


def create_toy_regression_dataset(num_samples=200, input_dim=10, random_state=42):
    rng = np.random.RandomState(random_state)
    X = rng.randn(num_samples, input_dim)
    y = np.sin(X[:, 0]) + np.log(np.abs(X[:, 1]) + 1) + 0.1 * rng.randn(num_samples)
    y = y.reshape(-1, 1)
    return X, y


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)


def main():
    X_train, y_train = create_toy_regression_dataset(num_samples=200, input_dim=10)
    X_test, y_test = create_toy_regression_dataset(num_samples=50, input_dim=10, random_state=24)

    # Use only first 10 samples from training set as in your example
    # X_train, y_train = X_train[:50], y_train[:50]

    # Initialize scalers
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    # Fit scaler on training data and transform both train and test inputs
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # Fit scaler on training targets and transform train targets
    y_train_scaled = scaler_y.fit_transform(y_train)

    # Initialize and train model on scaled data
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 128, 64),
        lr=0.02,
        epochs=100,
        activation="relu",
        loss="mse",
        use_dropout=False,  # turn on dropout
        dropout_rate=0.2,  # if your MLPRegressor supports it
        batch_size=50,
        random_state=42
    )
    mlp.fit(X_train_scaled, y_train_scaled, verbose=True)

    # Predict on scaled test and train data
    y_pred_test_scaled = mlp.predict(X_test_scaled)
    y_pred_train_scaled = mlp.predict(X_train_scaled)

    # Inverse transform predictions back to original scale
    y_pred_test = scaler_y.inverse_transform(y_pred_test_scaled)
    y_pred_train = scaler_y.inverse_transform(y_pred_train_scaled)

    # Calculate metrics on original scale
    mse_test = np.mean((y_pred_test - y_test) ** 2)
    mse_train = np.mean((y_pred_train - y_train) ** 2)
    r2_test = r2_score(y_test, y_pred_test)
    r2_train = r2_score(y_train, y_pred_train)

    print(f"\nTest MSE: {mse_test:.6f}")
    print(f"Train MSE: {mse_train:.6f}")
    print(f"Test R² Score: {r2_test:.4f}")
    print(f"Train R² Score: {r2_train:.4f}")


if __name__ == "__main__":
    main()
