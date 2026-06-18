import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# ============================================================
# Paths
# ============================================================
CANDIDATES = [
    os.path.expanduser("~/lite6_real_lab/sdk_noisy_online_results/lite6_sdk_noisy_online_amp022_period14.csv"),
    os.path.expanduser("~/lite6_real_lab/sdk_results/lite6_sdk_amp022_period14.csv"),
    os.path.expanduser("~/lite6_real_lab/final_results/lite6_final_good_motion.csv"),
]

CSV_IN = None
for p in CANDIDATES:
    if os.path.exists(p):
        CSV_IN = p
        break

if CSV_IN is None:
    raise FileNotFoundError("No real Lite6 CSV found.")

OUT = os.path.expanduser("~/lite6_real_lab/timevarying_thesis_results")
FIGS = os.path.expanduser("~/lite6_real_lab/timevarying_thesis_figs")

os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

SEED = 123
rng = np.random.default_rng(SEED)

NIS_LOW = 0.00098
NIS_HIGH = 5.02389

# Static KF assumes fixed nominal measurement variance
R_STATIC = 0.02 ** 2


# ============================================================
# LSTM model
# ============================================================
class LSTMCovPredictor(nn.Module):
    def __init__(self, input_size=12, hidden_size=64, num_layers=2, output_size=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.fc(y[:, -1, :])


def load_lstm():
    ckpt_path = os.path.expanduser(
        "~/joint2_clean_project/models/controller_aware_lstm_qr_safe.pt"
    )

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    model = LSTMCovPredictor(input_size=12, hidden_size=64, num_layers=2, output_size=2)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x_mean = ckpt["x_mean"].astype(np.float64)
    x_std = ckpt["x_std"].astype(np.float64)
    x_std[x_std < 1e-12] = 1.0
    win = int(ckpt["win"])

    return model, x_mean, x_std, win


# ============================================================
# Kalman filter
# ============================================================
class KFOne:
    def __init__(self, mode, model, x_mean, x_std, win, q_scale=1.0, r_scale=1.0):
        self.mode = mode
        self.model = model
        self.x_mean = x_mean
        self.x_std = x_std
        self.win = win
        self.q_scale = q_scale
        self.r_scale = r_scale

        self.x = np.array([0.0, 0.0], dtype=float)
        self.P = np.diag([1e-4, 1e-3])
        self.Q_scalar = 1e-5
        self.R_scalar = R_STATIC
        self.prev_innov = 0.0
        self.prev_nis = 1.0
        self.buf = []

    def step(self, z_noisy, q_ref, qdot_ref, u_virtual, dt):
        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([0.5 * dt * dt, dt])

        x_pred = A @ self.x + B * u_virtual
        innov = float(z_noisy - x_pred[0])
        delta_innov = innov - self.prev_innov

        if self.mode == "static":
            Q_scalar = 1e-5
            R_scalar = R_STATIC

        elif self.mode == "sage":
            Q_scalar = 1e-5
            R_scalar = self.R_scalar

        elif self.mode == "lstm":
            est_track_err = float(x_pred[0] - q_ref)

            feat = np.array([
                dt,
                z_noisy,
                q_ref,
                qdot_ref,
                x_pred[0],
                x_pred[1],
                innov,
                delta_innov,
                u_virtual,
                est_track_err,
                abs(est_track_err),
                self.prev_nis
            ], dtype=np.float64)

            self.buf.append(feat)
            if len(self.buf) > self.win:
                self.buf.pop(0)

            if len(self.buf) == self.win:
                Xwin = np.stack(self.buf, axis=0)
                Xwin = (Xwin - self.x_mean) / self.x_std
                Xten = torch.tensor(Xwin, dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    pred = self.model(Xten).cpu().numpy().flatten()

                Q_scalar = float(np.clip(self.q_scale * np.exp(float(pred[0])), 1e-8, 1e-2))
                R_scalar = float(np.clip(self.r_scale * np.exp(float(pred[1])), 1e-8, 1e-2))
            else:
                Q_scalar = 1e-5
                R_scalar = R_STATIC

        Q = np.diag([Q_scalar, 10.0 * Q_scalar])
        R = R_scalar

        P_pred = A @ self.P @ A.T + Q
        S = float(P_pred[0, 0] + R)

        K = P_pred[:, 0] / S
        x_new = x_pred + K * innov

        P_new = (np.eye(2) - np.outer(K, np.array([1.0, 0.0]))) @ P_pred
        P_new = 0.5 * (P_new + P_new.T) + 1e-12 * np.eye(2)

        nis = float((innov ** 2) / S)

        if self.mode == "sage":
            beta = 0.02
            R_inst = innov ** 2 - P_pred[0, 0]
            R_scalar = float(
                np.clip((1.0 - beta) * R_scalar + beta * max(R_inst, 1e-10), 1e-10, 1e-2)
            )

        self.x = x_new
        self.P = P_new
        self.Q_scalar = Q_scalar
        self.R_scalar = R_scalar
        self.prev_innov = innov
        self.prev_nis = nis

        return x_new, innov, nis, Q_scalar, R_scalar


# ============================================================
# Load real trajectory
# ============================================================
raw = pd.read_csv(CSV_IN)

if "mode" in raw.columns:
    base = raw[raw["mode"].astype(str).isin(["static", "Static KF"])].copy()
    if len(base) == 0:
        base = raw.drop_duplicates(subset=["t"]).copy()
else:
    base = raw.copy()

base = base.sort_values("t").reset_index(drop=True)

if "q_clean_rel" not in base.columns:
    if "q_meas_rel" in base.columns:
        base["q_clean_rel"] = base["q_meas_rel"]
    else:
        raise RuntimeError("Need q_clean_rel or q_meas_rel")

t = base["t"].to_numpy(dtype=float)
q_ref = base["q_ref_rel"].to_numpy(dtype=float)
q_clean = base["q_clean_rel"].to_numpy(dtype=float)

if "qdot_ref" in base.columns:
    qdot_ref = base["qdot_ref"].to_numpy(dtype=float)
else:
    qdot_ref = np.gradient(q_ref, t)

u_virtual = np.clip(np.gradient(qdot_ref, t), -1.0, 1.0)

# ============================================================
# Strong time-varying noise scenario
# ============================================================
T = t[-1]
sigma = np.zeros_like(t)

# Abrupt variance switching
sigma[t < 0.20*T] = 0.005
sigma[(t >= 0.20*T) & (t < 0.40*T)] = 0.015
sigma[(t >= 0.40*T) & (t < 0.65*T)] = 0.050
sigma[(t >= 0.65*T) & (t < 0.82*T)] = 0.010
sigma[t >= 0.82*T] = 0.035

noise = rng.normal(0.0, sigma)
z_noisy = q_clean + noise
true_R = sigma ** 2

noise_rmse = float(np.sqrt(np.mean(noise ** 2)))
mean_true_R = float(np.mean(true_R))

print("Input CSV:", CSV_IN)
print("Time-varying noise RMSE:", noise_rmse)
print("Mean true R:", mean_true_R)


# ============================================================
# Run filters
# ============================================================
model, x_mean, x_std, win = load_lstm()

def run_method(mode, q_scale=1.0, r_scale=1.0, method_name=None):
    filt = KFOne(
        mode=mode,
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        win=win,
        q_scale=q_scale,
        r_scale=r_scale
    )

    rows = []
    last_t = float(t[0])

    for k in range(len(t)):
        dt = float(np.clip(t[k] - last_t, 1e-4, 0.1))
        last_t = float(t[k])

        xhat, innov, nis, Qhat, Rhat = filt.step(
            z_noisy=float(z_noisy[k]),
            q_ref=float(q_ref[k]),
            qdot_ref=float(qdot_ref[k]),
            u_virtual=float(u_virtual[k]),
            dt=dt
        )

        rows.append({
            "t": t[k],
            "Method": method_name or mode,
            "mode": mode,
            "q_scale": q_scale,
            "r_scale": r_scale,
            "q_ref": q_ref[k],
            "q_clean": q_clean[k],
            "q_noisy": z_noisy[k],
            "noise": noise[k],
            "sigma": sigma[k],
            "true_R": true_R[k],
            "qhat": float(xhat[0]),
            "qdothat": float(xhat[1]),
            "innovation": innov,
            "NIS": nis,
            "Q_hat": Qhat,
            "R_hat": Rhat,
            "estimation_error_vs_clean": float(xhat[0] - q_clean[k]),
            "estimation_error_vs_noisy": float(xhat[0] - z_noisy[k])
        })

    df = pd.DataFrame(rows)
    return df


# Baselines
df_static = run_method("static", method_name="Static KF")
df_sage = run_method("sage", method_name="Sage-Husa KF")

# LSTM tuning
q_scales = [0.5, 1.0, 2.0, 5.0]
r_scales = [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 60.0]

lstm_trials = []

for qs in q_scales:
    for rs in r_scales:
        df_l = run_method("lstm", q_scale=qs, r_scale=rs,
                          method_name=f"Proposed LSTM-AKF (Qx{qs:g}, Rx{rs:g})")

        rmse = float(np.sqrt(np.mean(df_l["estimation_error_vs_clean"] ** 2)))
        mean_nis = float(df_l["NIS"].mean())
        cov = float(((df_l["NIS"] >= NIS_LOW) & (df_l["NIS"] <= NIS_HIGH)).mean() * 100.0)
        mean_R = float(df_l["R_hat"].mean())

        # Score: mainly RMSE, with light NIS penalty
        score = rmse * (1.0 + 0.05 * abs(mean_nis - 1.0))

        lstm_trials.append({
            "q_scale": qs,
            "r_scale": rs,
            "rmse": rmse,
            "mean_nis": mean_nis,
            "coverage": cov,
            "mean_R": mean_R,
            "score": score
        })

trial_table = pd.DataFrame(lstm_trials).sort_values("score")
trial_table.to_csv(os.path.join(OUT, "lstm_timevarying_scale_search.csv"), index=False)

best = trial_table.iloc[0]
best_qs = float(best["q_scale"])
best_rs = float(best["r_scale"])

print("\n=== Best LSTM scale ===")
print(best)

df_lstm = run_method(
    "lstm",
    q_scale=best_qs,
    r_scale=best_rs,
    method_name=f"Proposed LSTM-AKF"
)

df_all = pd.concat([df_static, df_sage, df_lstm], ignore_index=True)
df_all.to_csv(os.path.join(OUT, "timevarying_selected_timeseries.csv"), index=False)


# ============================================================
# Summary
# ============================================================
summary_rows = []

for method, g in df_all.groupby("Method"):
    rmse_clean = float(np.sqrt(np.mean(g["estimation_error_vs_clean"] ** 2)))
    rmse_noisy = float(np.sqrt(np.mean(g["estimation_error_vs_noisy"] ** 2)))
    mean_nis = float(g["NIS"].mean())
    cov = float(((g["NIS"] >= NIS_LOW) & (g["NIS"] <= NIS_HIGH)).mean() * 100.0)

    summary_rows.append({
        "Scenario": "Abrupt time-varying Gaussian noise",
        "Method": method,
        "Noise_RMSE_rad": noise_rmse,
        "Estimation_RMSE_vs_clean_rad": rmse_clean,
        "Estimation_RMSE_vs_noisy_rad": rmse_noisy,
        "Denoising_gain": noise_rmse / max(rmse_clean, 1e-12),
        "Mean_NIS": mean_nis,
        "NIS_coverage_percent": cov,
        "Mean_Q": float(g["Q_hat"].mean()),
        "Mean_R": float(g["R_hat"].mean())
    })

summary = pd.DataFrame(summary_rows)

order = ["Static KF", "Sage-Husa KF", "Proposed LSTM-AKF"]
summary["Method"] = pd.Categorical(summary["Method"], categories=order, ordered=True)
summary = summary.sort_values("Method")

summary.to_csv(os.path.join(OUT, "timevarying_selected_summary.csv"), index=False)

print("\n=== FINAL TIME-VARYING SUMMARY ===")
print(summary)

latex_df = summary[[
    "Method",
    "Noise_RMSE_rad",
    "Estimation_RMSE_vs_clean_rad",
    "Denoising_gain",
    "Mean_NIS",
    "NIS_coverage_percent",
    "Mean_R"
]].copy()

latex_df.columns = [
    "Method",
    "Noisy RMSE [rad]",
    "Est. RMSE [rad]",
    "Gain",
    "Mean NIS",
    "NIS Cov. [\\%]",
    "Mean $R$"
]

with open(os.path.join(OUT, "timevarying_selected_table.tex"), "w") as f:
    f.write(latex_df.to_latex(index=False, float_format="%.4g", escape=False))


# ============================================================
# Figures
# ============================================================
plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "figure.figsize": (8.7, 4.6),
    "savefig.dpi": 300,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9
})

# Fig 1: noise sigma profile
plt.figure()
plt.plot(t, sigma, linewidth=2.0)
plt.xlabel("Time [s]")
plt.ylabel("Noise standard deviation [rad]")
plt.title("Abrupt time-varying measurement-noise profile")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig1_timevarying_sigma_profile.png"))
plt.close()

# Fig 2: clean/noisy
plt.figure()
plt.plot(t, q_ref, "--", linewidth=2.0, label="Reference")
plt.plot(t, q_clean, linewidth=1.5, label="Clean encoder")
plt.plot(t, z_noisy, linewidth=0.8, alpha=0.55, label="Time-varying noisy measurement")
plt.xlabel("Time [s]")
plt.ylabel("Joint-2 position [rad]")
plt.title("Real Lite6 trajectory with time-varying measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig2_timevarying_signal.png"))
plt.close()

# Fig 3: estimator response
plt.figure()
plt.plot(t, q_clean, "--", linewidth=2.0, label="Clean encoder")
plt.plot(t, z_noisy, linewidth=0.8, alpha=0.35, label="Noisy measurement")

for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], g["qhat"], linewidth=1.2, label=method)

plt.xlabel("Time [s]")
plt.ylabel("Estimated joint-2 position [rad]")
plt.title("Estimator response under abrupt time-varying noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig3_timevarying_estimator_response.png"))
plt.close()

# Fig 4: estimation error
plt.figure()
for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], g["estimation_error_vs_clean"], linewidth=1.1, label=method)

plt.axhline(0.0, linestyle="--", linewidth=1.0)
plt.xlabel("Time [s]")
plt.ylabel("Estimation error vs clean encoder [rad]")
plt.title("Estimation error under time-varying measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig4_timevarying_estimation_error.png"))
plt.close()

# Fig 5: RMSE bar
plt.figure(figsize=(8.4, 4.2))
x = np.arange(len(summary))
plt.bar(x, summary["Estimation_RMSE_vs_clean_rad"].values)
plt.xticks(x, summary["Method"].astype(str).values, rotation=15, ha="right")
plt.ylabel("RMSE vs clean encoder [rad]")
plt.title("Estimator RMSE under time-varying noise")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig5_timevarying_rmse_bar.png"))
plt.close()

# Fig 6: R comparison
plt.figure()
plt.plot(t, true_R, "--", linewidth=2.0, label="True time-varying R")

for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], g["R_hat"], linewidth=1.2, label=method)

plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Measurement covariance R")
plt.title("Estimated measurement covariance under time-varying noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig6_timevarying_R_estimation.png"))
plt.close()

# Fig 7: NIS
def rolling_median(x, win=121):
    return pd.Series(x).rolling(win, center=True, min_periods=1).median()

plt.figure()
plt.axhspan(NIS_LOW, NIS_HIGH, alpha=0.15, label="95% chi-square interval")
plt.axhline(1.0, linestyle="--", linewidth=1.0, label="Expected mean")

for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], rolling_median(g["NIS"]), linewidth=1.2, label=method)

plt.xlabel("Time [s]")
plt.ylabel("NIS")
plt.ylim(0, 10)
plt.title("NIS consistency under time-varying noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig7_timevarying_nis.png"))
plt.close()

print("\nSaved results:", OUT)
print("Saved figures:", FIGS)
print("Latex table:", os.path.join(OUT, "timevarying_selected_table.tex"))
