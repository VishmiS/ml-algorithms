import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, r2_score

# --- Import your implementations ---
from mlab.svm._svm import SVM, SVC, SVR


# -------------------------------
# Classification Test for SVM and SVC
# -------------------------------
X_cls, y_cls = make_classification(
    n_samples=200,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    random_state=42
)

# --- SVM Test (Your custom SVM class) ---
svm = SVM(C=1.0, lr=0.01, max_iter=1000, verbose=True)
svm.fit(X_cls, y_cls)
y_pred_svm = svm.predict(X_cls)
acc_svm = accuracy_score(y_cls, y_pred_svm)
print(f"SVM Accuracy: {acc_svm:.4f}")

# --- SVC Test (Your custom SVC class) ---
svc = SVC(C=1.0, lr=0.01, max_iter=1000, verbose=True)
svc.fit(X_cls, y_cls)
y_pred_svc = svc.predict(X_cls)
acc_svc = accuracy_score(y_cls, y_pred_svc)
print(f"SVC Accuracy: {acc_svc:.4f}")


# -------------------------------
# Regression Test for SVR (Extended Analysis)
# -------------------------------
X_reg, y_reg = make_regression(n_samples=200, n_features=1, noise=10, random_state=42)

# --- SVR Test (Your custom SVR class) ---
svr = SVR(C=1.0, lr=0.01, max_iter=5000, verbose=True)
svr.fit(X_reg, y_reg)
y_pred_svr = svr.predict(X_reg)

# Metrics for analysis
mse = mean_squared_error(y_reg, y_pred_svr)
mae = mean_absolute_error(y_reg, y_pred_svr)
r2 = r2_score(y_reg, y_pred_svr)

print("\n--- SVR Performance Metrics ---")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"R^2 Score: {r2:.4f} (1.0 = perfect fit, 0.0 = predicts mean)")

# Additional basic stats on prediction errors
errors = y_pred_svr - y_reg
print("\n--- SVR Error Statistics ---")
print(f"Mean Error: {errors.mean():.4f}")
print(f"Std of Errors: {errors.std():.4f}")
print(f"Max Absolute Error: {np.max(np.abs(errors)):.4f}")
