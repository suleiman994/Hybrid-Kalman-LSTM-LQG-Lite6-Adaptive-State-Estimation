import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
from scipy.linalg import solve_discrete_are

base = "/home/suleiman/joint2_clean_project"
data_file = f"{base}/results/offline_20levels/joint2_20level_dataset.csv"
model_file = f"{base}/models/lstm_qr_20level.pt"
outdir = f"{base}/results/lqr_lqg_offline_v2"
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(data_file)

t = df["t"].to_numpy()
q_ref = df["q_true"].to_numpy()

if "qdot_true" in df.columns:
    qdot_ref = df["qdot_true"].to_numpy()
else:
    qdot_ref = np.gradient(q_ref, t)

R_true = df["R_true"].to_numpy()
Q_true = df["Q_true"].to_numpy() if "Q_true" in df.columns else np.ones_like(R_true) * 1e-6

N = len(df)
dt = float(np.median(np.diff(t)))

A = np.array([[1.0, dt],
              [0.0, 1.0]])
B = np.array([[0.5 * dt**2],
              [dt]])
H = np.array([[1.0, 0.0]])

qddot_ref = np.gradient(qdot_ref, t)

Q_lqr = np.diag([100.0, 1.0])
R_lqr = np.array([[0.01]])

P_lqr = solve_discrete_are(A, B, Q_lqr, R_lqr)
K_lqr = np.linalg.inv(B.T @ P_lqr @ B + R_lqr) @ (B.T @ P_lqr @ A)

u_max = 2.0

class LSTMQR(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(7, 64, 2, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.fc(y[:, -1, :])

ckpt = torch.load(model_file, map_location="cpu", weights_only=False)
model = LSTMQR()
model.load_state_dict(ckpt["model_state"])
model.eval()

x_mean = ckpt["x_mean"]
x_std = ckpt["x_std"]
win = int(ckpt["win"])

rng = np.random.default_rng(7)
noise_seq = rng.normal(0.0, np.sqrt(R_true), size=N)

Q_static = float(np.median(Q_true))
R_static = float(np.median(R_true))

def simulate(method):
    x_true = np.array([[q_ref[0]], [qdot_ref[0]]])
    x_est = np.array([[q_ref[0] + noise_seq[0]], [0.0]])
    P = np.diag([0.01, 1.0])

    prev_innov = 0.0
    feature_buffer = []

    q_log = []
    qdot_log = []
    qhat_log = []
    qdothat_log = []
    z_log = []
    u_log = []
    err_log = []

    for k in range(N):
        x_ref = np.array([[q_ref[k]], [qdot_ref[k]]])
        u_ff = float(qddot_ref[k])

        if method == "LQR_true_state":
            x_ctrl = x_true
        else:
            x_ctrl = x_est

        u_fb = float((-K_lqr @ (x_ctrl - x_ref)).item())
        u = u_ff + u_fb
        u = float(np.clip(u, -u_max, u_max))

        x_true = A @ x_true + B * u

        z = float(x_true[0, 0] + noise_seq[k])

        x_pred = A @ x_est + B * u
        P_pred = A @ P @ A.T

        innovation = float(z - (H @ x_pred)[0, 0])
        delta_innovation = innovation - prev_innov
        prev_innov = innovation

        if method == "LQG_static_KF":
            Qk = Q_static * np.eye(2)
            Rk = np.array([[R_static]])

        elif method == "LQG_LSTM_adaptive_KF":
            feat = np.array([
                dt,
                z,
                x_pred[0, 0],
                x_pred[1, 0],
                innovation,
                delta_innovation,
                u
            ], dtype=np.float32)

            feature_buffer.append(feat)

            if len(feature_buffer) >= win:
                X = np.array(feature_buffer[-win:], dtype=np.float32)
                Xn = (X - x_mean) / x_std

                with torch.no_grad():
                    xb = torch.tensor(Xn, dtype=torch.float32).unsqueeze(0)
                    pred_log = model(xb).numpy().flatten()
                    pred = np.exp(pred_log)

                Q_hat = float(np.clip(pred[0], 1e-8, 1e-3))
                R_hat = float(np.clip(pred[1], 1e-7, 1e-2))
            else:
                Q_hat = Q_static
                R_hat = R_static

            Qk = Q_hat * np.eye(2)
            Rk = np.array([[R_hat]])

        else:
            Qk = Q_static * np.eye(2)
            Rk = np.array([[R_static]])

        if method == "LQR_true_state":
            x_est = x_true.copy()
        else:
            P_pred = P_pred + Qk
            y = np.array([[z]]) - H @ x_pred
            S = H @ P_pred @ H.T + Rk
            Kf = P_pred @ H.T @ np.linalg.inv(S)

            x_est = x_pred + Kf @ y
            I = np.eye(2)
            P = (I - Kf @ H) @ P_pred @ (I - Kf @ H).T + Kf @ Rk @ Kf.T

        q_log.append(x_true[0, 0])
        qdot_log.append(x_true[1, 0])
        qhat_log.append(x_est[0, 0])
        qdothat_log.append(x_est[1, 0])
        z_log.append(z)
        u_log.append(u)
        err_log.append(x_true[0, 0] - q_ref[k])

    q_log = np.array(q_log)
    qdot_log = np.array(qdot_log)
    qhat_log = np.array(qhat_log)
    qdothat_log = np.array(qdothat_log)
    u_log = np.array(u_log)
    err_log = np.array(err_log)

    return {
        "method": method,
        "q": q_log,
        "qdot": qdot_log,
        "qhat": qhat_log,
        "qdothat": qdothat_log,
        "z": np.array(z_log),
        "u": u_log,
        "err": err_log,
        "metrics": {
            "method": method,
            "tracking_rmse_q": float(np.sqrt(np.mean(err_log**2))),
            "estimation_rmse_q": float(np.sqrt(np.mean((qhat_log - q_log)**2))),
            "estimation_rmse_qdot": float(np.sqrt(np.mean((qdothat_log - qdot_log)**2))),
            "control_energy": float(np.mean(u_log**2)),
            "max_abs_u": float(np.max(np.abs(u_log)))
        }
    }

methods = [
    "LQR_true_state",
    "LQG_static_KF",
    "LQG_LSTM_adaptive_KF"
]

runs = [simulate(m) for m in methods]

summary = pd.DataFrame([r["metrics"] for r in runs])
summary.to_csv(f"{outdir}/lqr_lqg_comparison_v2.csv", index=False)

res = pd.DataFrame({
    "t": t,
    "q_ref": q_ref,
    "qdot_ref": qdot_ref
})

for r in runs:
    name = r["method"]
    res[f"q_{name}"] = r["q"]
    res[f"qhat_{name}"] = r["qhat"]
    res[f"u_{name}"] = r["u"]
    res[f"err_{name}"] = r["err"]

res.to_csv(f"{outdir}/lqr_lqg_results_v2.csv", index=False)

plt.figure(figsize=(10,5))
plt.plot(t, q_ref, label="reference", linewidth=2)
for r in runs:
    plt.plot(t, r["q"], label=r["method"])
plt.xlabel("Time [s]")
plt.ylabel("Joint 2 position [rad]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/lqr_lqg_tracking_v2.png", dpi=200)

plt.figure(figsize=(10,4))
for r in runs:
    plt.plot(t, r["err"], label=r["method"])
plt.xlabel("Time [s]")
plt.ylabel("Tracking error [rad]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/lqr_lqg_tracking_error_v2.png", dpi=200)

plt.figure(figsize=(10,4))
for r in runs:
    plt.plot(t, r["u"], label=r["method"])
plt.xlabel("Time [s]")
plt.ylabel("Control input")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/lqr_lqg_control_input_v2.png", dpi=200)

print("SUMMARY")
print(summary.to_string(index=False))
print("Saved:", outdir)
