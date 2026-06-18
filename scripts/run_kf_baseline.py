import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, json

inp = "/home/suleiman/joint2_clean_project/data/joint2_slow_noisy_sigma003.csv"
outdir = "/home/suleiman/joint2_clean_project/results/kf_baseline"
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(inp)

t = df["t"].to_numpy()
z = df["q2_meas"].to_numpy()
q_true = df["q2_true"].to_numpy()
qdot_true = df["q2dot_true"].to_numpy()
sigma = float(df["noise_sigma"].iloc[0])

R = np.array([[sigma**2]])
H = np.array([[1.0, 0.0]])

# process noise tuning
q_acc = 2.0

x = np.array([[z[0]], [0.0]])      # [q, qdot]
P = np.diag([0.01, 1.0])

xs = []
nis_list = []
nees_list = []

for k in range(len(t)):
    if k == 0:
        dt = np.median(np.diff(t))
    else:
        dt = max(t[k] - t[k-1], 1e-6)

    A = np.array([[1.0, dt],
                  [0.0, 1.0]])

    G = np.array([[0.5 * dt**2],
                  [dt]])

    Q = q_acc * (G @ G.T)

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

    xs.append(x.flatten())

    nis = float(y.T @ np.linalg.inv(S) @ y)
    nis_list.append(nis)

    e = np.array([[q_true[k]], [qdot_true[k]]]) - x
    nees = float(e.T @ np.linalg.inv(P) @ e)
    nees_list.append(nees)

xs = np.array(xs)
q_hat = xs[:, 0]
qdot_hat = xs[:, 1]

rmse_q = float(np.sqrt(np.mean((q_hat - q_true)**2)))
rmse_qdot = float(np.sqrt(np.mean((qdot_hat - qdot_true)**2)))

metrics = {
    "method": "KF baseline",
    "q_acc": q_acc,
    "R": float(R[0,0]),
    "sigma": sigma,
    "rmse_q": rmse_q,
    "rmse_qdot": rmse_qdot,
    "mean_NIS": float(np.mean(nis_list)),
    "mean_NEES": float(np.mean(nees_list)),
    "samples": int(len(df)),
    "duration": float(t[-1])
}

with open(os.path.join(outdir, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

res = df.copy()
res["q2_hat_kf"] = q_hat
res["q2dot_hat_kf"] = qdot_hat
res["nis"] = nis_list
res["nees"] = nees_list
res.to_csv(os.path.join(outdir, "kf_results.csv"), index=False)

plt.figure(figsize=(10,5))
plt.plot(t, q_true, label="q_true")
plt.plot(t, z, label="q_meas", alpha=0.4)
plt.plot(t, q_hat, label="KF estimate")
plt.xlabel("Time [s]")
plt.ylabel("Joint 2 position [rad]")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(outdir, "kf_position.png"), dpi=200)

plt.figure(figsize=(10,4))
plt.plot(t, q_hat - q_true)
plt.xlabel("Time [s]")
plt.ylabel("Position error [rad]")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(outdir, "kf_error.png"), dpi=200)

print(json.dumps(metrics, indent=4))
print("Saved results to:", outdir)
