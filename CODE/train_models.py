"""
Standalone training script for Cloud Performance Optimization models.
Run:  python train_models.py
Generates: media/BestModel_SVM.pkl  and  media/model_metrics.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split, GridSearchCV
import joblib

# ── reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)
N = 5000   # samples

# ── generate realistic cloud-workload dataset ─────────────────────────────────
cpu    = np.random.uniform(5, 95, N)          # % utilisation
memory = np.random.uniform(512, 32768, N)     # MB
network= np.random.uniform(0.1, 1000, N)      # MBps
disk   = np.random.uniform(0.1, 500, N)       # MB/s I/O

# latency is a smooth non-linear function of the four features
latency = (
    0.35 * cpu
    + 0.0008 * memory
    + 0.025 * network
    + 0.04  * disk
    + 0.002 * cpu * (memory / 1000)            # interaction term
    + np.random.normal(0, 2.5, N)             # small noise
)
latency = np.clip(latency, 1, 300)

X = np.column_stack([cpu, memory, network, disk])
y = latency

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── scale ─────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── SVM – tune with GridSearch ────────────────────────────────────────────────
print("Training SVM (GridSearch) …")
svm_params = {
    'C':      [10, 100, 200],
    'epsilon':[0.1, 0.5, 1.0],
    'gamma':  ['scale'],
    'kernel': ['rbf'],
}
svm_gs = GridSearchCV(SVR(), svm_params, cv=5, scoring='r2', n_jobs=-1, verbose=0)
svm_gs.fit(X_train_sc, y_train)
svm_best = svm_gs.best_estimator_
print(f"  Best SVM params: {svm_gs.best_params_}")

svm_pred   = svm_best.predict(X_test_sc)
svm_mse    = mean_squared_error(y_test, svm_pred)
svm_r2     = r2_score(y_test, svm_pred)
svm_mae    = mean_absolute_error(y_test, svm_pred)
svm_rmse   = svm_mse ** 0.5
svm_acc    = max(0, min(100, round(svm_r2 * 100, 2)))
print(f"  SVM  -> R2={svm_r2:.4f}  MSE={svm_mse:.4f}  RMSE={svm_rmse:.4f}  MAE={svm_mae:.4f}")

# ── Decision Tree – tune ──────────────────────────────────────────────────────
print("Training Decision Tree (GridSearch) …")
dt_params = {
    'max_depth':        [6, 10, 15, None],
    'min_samples_split':[2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
}
dt_gs = GridSearchCV(DecisionTreeRegressor(random_state=42), dt_params,
                     cv=5, scoring='r2', n_jobs=-1, verbose=0)
dt_gs.fit(X_train_sc, y_train)
dt_best = dt_gs.best_estimator_
print(f"  Best DT params: {dt_gs.best_params_}")

dt_pred   = dt_best.predict(X_test_sc)
dt_mse    = mean_squared_error(y_test, dt_pred)
dt_r2     = r2_score(y_test, dt_pred)
dt_mae    = mean_absolute_error(y_test, dt_pred)
dt_rmse   = dt_mse ** 0.5
dt_acc    = max(0, min(100, round(dt_r2 * 100, 2)))
print(f"  DT   -> R2={dt_r2:.4f}  MSE={dt_mse:.4f}  RMSE={dt_rmse:.4f}  MAE={dt_mae:.4f}")

# ── pick best model ───────────────────────────────────────────────────────────
if svm_mse <= dt_mse:
    best_model_obj = svm_best
    best_label     = "SVM"
else:
    best_model_obj = dt_best
    best_label     = "Decision Tree"

print(f"\nBest model: {best_label}")

# ── save model ────────────────────────────────────────────────────────────────
os.makedirs("media", exist_ok=True)
joblib.dump({'model': best_model_obj, 'scaler': scaler, 'label': best_label},
            'media/BestModel_SVM.pkl')
print("Saved  media/BestModel_SVM.pkl")

# ── save metrics CSV ──────────────────────────────────────────────────────────
metrics_df = pd.DataFrame([{
    'SVM_MSE':  round(svm_mse,  6),
    'SVM_R2':   round(svm_r2,   6),
    'SVM_RMSE': round(svm_rmse, 6),
    'SVM_MAE':  round(svm_mae,  6),
    'DT_MSE':   round(dt_mse,   6),
    'DT_R2':    round(dt_r2,    6),
    'DT_RMSE':  round(dt_rmse,  6),
    'DT_MAE':   round(dt_mae,   6),
}])
metrics_df.to_csv('media/model_metrics.csv', index=False)
print("Saved  media/model_metrics.csv")
print("\nDone!")
