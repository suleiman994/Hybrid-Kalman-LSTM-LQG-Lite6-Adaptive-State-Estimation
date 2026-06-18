import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
import os

base = "/home/suleiman/joint2_clean_project"
outdir = f"{base}/results/offline_20levels"

data_file = f"{outdir}/joint2_20level_dataset.csv"
all_file  = f"{outdir}/all_results.csv"
table_file = f"{outdir}/comparison_table.csv"

df = pd.read_csv(data_file)
res_old = pd.read_csv(all_file)

t = df["t"].to_numpy()
q_true = df["q_true"].to_numpy()
qdot_true = df["qdot_true"].to_numpy()
z = df["z"].to_numpy()
Q_true = df["Q_true"].to_numpy()
R_true = df["R_true"].to_numpy()
N = len(df)

H = np.array([[1.0, 0.0]])

# Sage-Husa configuration
b = 0.02                  # forgetting/adaptation factor
Q_nom = np.median(Q_true) # keep Q fixed
R_adapt = np.median(R_true)

R_min = 1e-8
R_max = 1e-2

x = np.array([[z[0]], [0.0]])
P = np.diag([0.01, 1.0])

qhat, qdothat = [], []
nis, nees = [], []
R_hist = []

for k in range(N):
    dt = np.median(np.diff(t)) if k == 0 else max(t[k] - t[k-1], 1e-6)

    A = np.array([[1.0, dt],
                  [0.0, 1.0]])

    Q = Q_nom * np.eye(2)
    R = np.array([[R_adapt]])

    # prediction
    x_pred = A @ x
    P_pred = A @ P @ A.T + Q

    # innovation
    y = np.array([[z[k]]]) - H @ x_pred
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)

    # update
    x = x_pred + K @ y
    I = np.eye(2)
    P = (I - K @ H) @ P_pred @ (I - K @ H).T + K @ R @ K.T

    # Sage-Husa R update:
    # R_k = (1-b) R_{k-1} + b (innovation^2 - H P_pred H^T)
    R_new = (1 - b) * R_adapt + b * (float(y[0,0]**2) - float((H @ P_pred @ H.T)[0,0]))
    R_adapt = float(np.clip(R_new, R_min, R_max))

    qhat.append(x[0,0])
    qdothat.append(x[1,0])
    R_hist.append(R_adapt)

    nis.append((y.T @ np.linalg.inv(S) @ y).item())

    e = np.array([[q_true[k]], [qdot_true[k]]]) - x
    nees.append((e.T @ np.linalg.inv(P) @ e).item())

qhat = np.array(qhat)
qdothat = np.array(qdothat)
nis = np.array(nis)
nees = np.array(nees)
R_hist = np.array(R_hist)

nis_low, nis_high = chi2.ppf([0.025, 0.975], df=1)
nees_low, nees_high = chi2.ppf([0.025, 0.975], df=2)

metrics = {
    "method": "Sage-Husa KF",
    "rmse_q": np.sqrt(np.mean((qhat - q_true)**2)),
    "rmse_qdot": np.sqrt(np.mean((qdothat - qdot_true)**2)),
    "mean_NIS": np.mean(nis),
    "mean_NEES": np.mean(nees),
    "NIS_95_coverage_percent": np.mean((nis >= nis_low) & (nis <= nis_high)) * 100,
    "NEES_95_coverage_percent": np.mean((nees >= nees_low) & (nees <= nees_high)) * 100,
}

# save sage-husa result
sage = df.copy()
sage["qhat_sage_husa"] = qhat
sage["qdothat_sage_husa"] = qdothat
sage["R_sage_husa"] = R_hist
sage["nis_sage_husa"] = nis
sage["nees_sage_husa"] = nees
sage.to_csv(f"{outdir}/sage_husa_results.csv", index=False)

# update all_results
res_old["qhat_sage_husa"] = qhat
res_old["qdothat_sage_husa"] = qdothat
res_old["R_sage_husa"] = R_hist
res_old["nis_sage_husa"] = nis
res_old["nees_sage_husa"] = nees
res_old.to_csv(all_file, index=False)

# update comparison table
table = pd.read_csv(table_file)
table = table[table["method"] != "Sage-Husa KF"]
table = pd.concat([table, pd.DataFrame([metrics])], ignore_index=True)

order = ["Static KF", "Sage-Husa KF", "LSTM-adaptive KF"]
table["order"] = table["method"].map({m:i for i,m in enumerate(order)})
table = table.sort_values("order").drop(columns=["order"])
table.to_csv(table_file, index=False)

# plots
plt.figure(figsize=(10,5))
plt.plot(t, q_true, label="q_true")
plt.plot(t, z, label="q_meas", alpha=0.25)
plt.plot(t, res_old["qhat_static_kf"], label="Static KF")
plt.plot(t, qhat, label="Sage-Husa KF")
plt.plot(t, res_old["qhat_lstm_kf"], label="LSTM-adaptive KF")
plt.xlabel("Time [s]")
plt.ylabel("Joint 2 position [rad]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/position_comparison_three_methods.png", dpi=200)

plt.figure(figsize=(10,4))
plt.step(t, R_true, label="R_true")
plt.plot(t, R_hist, label="R_Sage-Husa")
plt.plot(t, res_old["R_hat"], label="R_LSTM")
plt.xlabel("Time [s]")
plt.ylabel("R")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/R_true_vs_adaptive_methods.png", dpi=200)

plt.figure(figsize=(10,4))
plt.plot(t, nis, label="Sage-Husa NIS")
plt.axhline(nis_low, linestyle="--", label="95% lower")
plt.axhline(nis_high, linestyle="--", label="95% upper")
plt.xlabel("Time [s]")
plt.ylabel("NIS, df=1")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/NIS_sage_husa_chi_square_bounds.png", dpi=200)

plt.figure(figsize=(10,4))
plt.plot(t, nees, label="Sage-Husa NEES")
plt.axhline(nees_low, linestyle="--", label="95% lower")
plt.axhline(nees_high, linestyle="--", label="95% upper")
plt.xlabel("Time [s]")
plt.ylabel("NEES, df=2")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/NEES_sage_husa_chi_square_bounds.png", dpi=200)

print("\nSAGE-HUSA METRICS")
for k,v in metrics.items():
    print(f"{k}: {v}")

print("\nUPDATED COMPARISON TABLE")
print(table.to_string(index=False))
print("\nSaved to:", outdir)
