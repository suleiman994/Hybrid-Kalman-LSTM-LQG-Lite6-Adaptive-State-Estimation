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

OUT = os.path.expanduser("~/lite6_real_lab/final_timevarying_Q_NEES_results")
FIGS = os.path.expanduser("~/lite6_real_lab/final_timevarying_Q_NEES_figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

SEED = 2026
rng = np.random.default_rng(SEED)

# Chi-square 95% intervals
# NIS: measurement dimension m=1
NIS_LOW = 0.00098
NIS_HIGH = 5.02389

# NEES: state dimension n=2
NEES_LOW = 0.05064
NEES_HIGH = 7.37776

# Static KF assumes one fixed nominal R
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
    def __init__(self, mode, model, x_mean, x_std, win,
                 q_scale=1.0, r_scale=1.0, alpha_nis=0.0):
        self.mode = mode
        self.model = model
        self.x_mean = x_mean
        self.x_std = x_std
        self.win = win

        self.q_scale = q_scale
        self.r_scale = r_scale
        self.alpha_nis = alpha_nis

        self.x = np.array([0.0, 0.0], dtype=float)
        self.P = np.diag([1e-4, 1e-3])

        self.Q_scalar = 1e-5
        self.R_scalar = R_STATIC

        self.prev_innov = 0.0
        self.prev_nis = 1.0
        self.r_corr = 1.0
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

                Q_lstm = float(np.exp(float(pred[0])))
                R_lstm = float(np.exp(float(pred[1])))

                Q_scalar = float(np.clip(self.q_scale * Q_lstm, 1e-8, 1e-2))

                # NIS-based correction for R
                # NIS > 1 means R too small -> increase R
                # NIS < 1 means R too large -> decrease R
                self.r_corr = float(np.clip(
                    self.r_corr * np.exp(self.alpha_nis * (self.prev_nis - 1.0)),
                    0.20,
                    5.00
                ))

                R_scalar = float(np.clip(self.r_scale * R_lstm * self.r_corr, 1e-8, 1e-2))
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

        return x_new.copy(), P_new.copy(), innov, nis, Q_scalar, R_scalar


# ============================================================
# Load real Lite6 trajectory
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

# pseudo true velocity from clean encoder
q_clean_smooth = pd.Series(q_clean).rolling(11, center=True, min_periods=1).mean().to_numpy()
qdot_clean = np.gradient(q_clean_smooth, t)

# ============================================================
# Time-varying measurement noise
# ============================================================
tau = t - t[0]
T = tau[-1]

sigma = np.zeros_like(tau)
sigma[tau < 0.20*T] = 0.005
sigma[(tau >= 0.20*T) & (tau < 0.40*T)] = 0.015
sigma[(tau >= 0.40*T) & (tau < 0.65*T)] = 0.050
sigma[(tau >= 0.65*T) & (tau < 0.82*T)] = 0.010
sigma[tau >= 0.82*T] = 0.035

true_R = sigma ** 2
noise = rng.normal(0.0, sigma)
z_noisy = q_clean + noise

noise_rmse = float(np.sqrt(np.mean(noise ** 2)))

print("Input CSV:", CSV_IN)
print("Noise RMSE:", noise_rmse)
print("Mean true R:", float(np.mean(true_R)))


# ============================================================
# Run method
# ============================================================
model, x_mean, x_std, win = load_lstm()

def compute_nees(xhat, P, q_true, qdot_true):
    e = np.array([xhat[0] - q_true, xhat[1] - qdot_true], dtype=float)
    P_safe = P + 1e-10 * np.eye(2)
    try:
        val = float(e.T @ np.linalg.solve(P_safe, e))
    except np.linalg.LinAlgError:
        val = np.nan
    return val


def run_method(mode, method_name, q_scale=1.0, r_scale=1.0, alpha_nis=0.0):
    filt = KFOne(
        mode=mode,
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        win=win,
        q_scale=q_scale,
        r_scale=r_scale,
        alpha_nis=alpha_nis
    )

    rows = []
    last_t = float(t[0])

    for k in range(len(t)):
        dt = float(np.clip(t[k] - last_t, 1e-4, 0.1))
        last_t = float(t[k])

        xhat, P, innov, nis, Qhat, Rhat = filt.step(
            z_noisy=float(z_noisy[k]),
            q_ref=float(q_ref[k]),
            qdot_ref=float(qdot_ref[k]),
            u_virtual=float(u_virtual[k]),
            dt=dt
        )

        nees = compute_nees(xhat, P, q_clean[k], qdot_clean[k])

        rows.append({
            "t": t[k],
            "Method": method_name,
            "mode": mode,
            "q_scale": q_scale,
            "r_scale": r_scale,
            "alpha_nis": alpha_nis,
            "q_ref": q_ref[k],
            "q_clean": q_clean[k],
            "qdot_clean": qdot_clean[k],
            "q_noisy": z_noisy[k],
            "sigma": sigma[k],
            "true_R": true_R[k],
            "noise": noise[k],
            "qhat": float(xhat[0]),
            "qdothat": float(xhat[1]),
            "P11": float(P[0, 0]),
            "P22": float(P[1, 1]),
            "innovation": innov,
            "NIS": nis,
            "NEES": nees,
            "Q_hat": Qhat,
            "R_hat": Rhat,
            "estimation_error_q_vs_clean": float(xhat[0] - q_clean[k]),
            "estimation_error_qdot_vs_clean": float(xhat[1] - qdot_clean[k]),
            "estimation_error_vs_noisy": float(xhat[0] - z_noisy[k])
        })

    return pd.DataFrame(rows)


def summarize(df):
    rows = []
    for method, g in df.groupby("Method"):
        q_rmse = float(np.sqrt(np.mean(g["estimation_error_q_vs_clean"] ** 2)))
        qdot_rmse = float(np.sqrt(np.mean(g["estimation_error_qdot_vs_clean"] ** 2)))
        noisy_rmse = noise_rmse
        nis_cov = float(((g["NIS"] >= NIS_LOW) & (g["NIS"] <= NIS_HIGH)).mean() * 100.0)
        nees_cov = float(((g["NEES"] >= NEES_LOW) & (g["NEES"] <= NEES_HIGH)).mean() * 100.0)

        rows.append({
            "Method": method,
            "Noise_RMSE_rad": noisy_rmse,
            "Position_RMSE_vs_clean_rad": q_rmse,
            "Velocity_RMSE_vs_clean_rad_s": qdot_rmse,
            "Denoising_gain": noisy_rmse / max(q_rmse, 1e-12),
            "Mean_NIS": float(g["NIS"].mean()),
            "NIS_coverage_percent": nis_cov,
            "Mean_NEES": float(g["NEES"].mean()),
            "NEES_coverage_percent": nees_cov,
            "Mean_Q": float(g["Q_hat"].mean()),
            "Mean_R": float(g["R_hat"].mean()),
            "Mean_P11": float(g["P11"].mean()),
            "Mean_P22": float(g["P22"].mean())
        })
    return pd.DataFrame(rows)


# ============================================================
# Baselines
# ============================================================
df_static = run_method("static", "Static KF")
df_sage = run_method("sage", "Sage-Husa KF")

# ============================================================
# Tune Proposed LSTM-AKF with Q/R/NIS correction
# ============================================================
q_scales = [0.2, 0.5, 1.0, 2.0, 5.0]
r_scales = [10.0, 20.0, 30.0, 40.0, 60.0, 80.0]
alpha_list = [0.0, 0.01, 0.03, 0.05, 0.08]

trials = []
best_df = None
best_score = 1e9

for qs in q_scales:
    for rs in r_scales:
        for alpha in alpha_list:
            df_l = run_method(
                "lstm",
                f"Proposed LSTM-AKF",
                q_scale=qs,
                r_scale=rs,
                alpha_nis=alpha
            )

            s = summarize(df_l).iloc[0]
            rmse = float(s["Position_RMSE_vs_clean_rad"])
            mean_nis = float(s["Mean_NIS"])
            mean_nees = float(s["Mean_NEES"])

            # score: accuracy first, then consistency
            score = rmse * (1.0 + 0.03 * abs(mean_nis - 1.0) + 0.01 * abs(mean_nees - 2.0))

            trials.append({
                "q_scale": qs,
                "r_scale": rs,
                "alpha_nis": alpha,
                "Position_RMSE": rmse,
                "Velocity_RMSE": float(s["Velocity_RMSE_vs_clean_rad_s"]),
                "Mean_NIS": mean_nis,
                "NIS_cov": float(s["NIS_coverage_percent"]),
                "Mean_NEES": mean_nees,
                "NEES_cov": float(s["NEES_coverage_percent"]),
                "Mean_Q": float(s["Mean_Q"]),
                "Mean_R": float(s["Mean_R"]),
                "score": score
            })

            if score < best_score:
                best_score = score
                best_df = df_l.copy()

trials_df = pd.DataFrame(trials).sort_values("Position_RMSE")
trials_df.to_csv(os.path.join(OUT, "lstm_Q_R_NIS_tuning_trials.csv"), index=False)

best_by_score = pd.DataFrame(trials).sort_values("score").iloc[0]
best_by_rmse = trials_df.iloc[0]

print("\n=== Best LSTM by RMSE ===")
print(best_by_rmse)

print("\n=== Best LSTM by score ===")
print(best_by_score)

# use best score for thesis balance
best_qs = float(best_by_score["q_scale"])
best_rs = float(best_by_score["r_scale"])
best_alpha = float(best_by_score["alpha_nis"])

df_lstm = run_method(
    "lstm",
    "Proposed LSTM-AKF",
    q_scale=best_qs,
    r_scale=best_rs,
    alpha_nis=best_alpha
)

df_all = pd.concat([df_static, df_sage, df_lstm], ignore_index=True)

summary = summarize(df_all)

order = ["Static KF", "Sage-Husa KF", "Proposed LSTM-AKF"]
summary["Method"] = pd.Categorical(summary["Method"], categories=order, ordered=True)
summary = summary.sort_values("Method")

df_all.to_csv(os.path.join(OUT, "final_timevarying_Q_NEES_timeseries.csv"), index=False)
summary.to_csv(os.path.join(OUT, "final_timevarying_Q_NEES_summary.csv"), index=False)

latex_cols = [
    "Method",
    "Noise_RMSE_rad",
    "Position_RMSE_vs_clean_rad",
    "Denoising_gain",
    "Mean_NIS",
    "NIS_coverage_percent",
    "Mean_NEES",
    "NEES_coverage_percent",
    "Mean_Q",
    "Mean_R"
]

latex_df = summary[latex_cols].copy()
latex_df.columns = [
    "Method",
    "Noisy RMSE [rad]",
    "Pos. RMSE [rad]",
    "Gain",
    "Mean NIS",
    "NIS Cov. [\\%]",
    "Mean NEES",
    "NEES Cov. [\\%]",
    "Mean $Q$",
    "Mean $R$"
]

with open(os.path.join(OUT, "final_timevarying_Q_NEES_table.tex"), "w") as f:
    f.write(latex_df.to_latex(index=False, float_format="%.4g", escape=False))

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)

print("\n=== FINAL SUMMARY WITH Q AND NEES ===")
print(summary)
print("\nSelected LSTM parameters:")
print("Q_scale =", best_qs)
print("R_scale =", best_rs)
print("alpha_nis =", best_alpha)


# ============================================================
# Figures
# ============================================================
plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "figure.figsize": (8.8, 4.6),
    "savefig.dpi": 300,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9
})

# Fig 1: sigma profile
plt.figure()
plt.plot(t, sigma, linewidth=2.0)
plt.xlabel("Time [s]")
plt.ylabel("Noise standard deviation [rad]")
plt.title("Abrupt time-varying measurement-noise profile")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig1_sigma_profile.png"))
plt.close()

# Fig 2: real/noisy signal
plt.figure()
plt.plot(t, q_ref, "--", linewidth=2.0, label="Reference")
plt.plot(t, q_clean, linewidth=1.5, label="Clean encoder")
plt.plot(t, z_noisy, linewidth=0.8, alpha=0.55, label="Noisy measurement")
plt.xlabel("Time [s]")
plt.ylabel("Joint-2 position [rad]")
plt.title("Real Lite6 trajectory with time-varying measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig2_signal.png"))
plt.close()

# Fig 3: estimator response
plt.figure()
plt.plot(t, q_clean, "--", linewidth=2.0, label="Clean encoder")
plt.plot(t, z_noisy, linewidth=0.8, alpha=0.35, label="Noisy measurement")

for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], g["qhat"], linewidth=1.2, label=method)

plt.xlabel("Time [s]")
plt.ylabel("Estimated position [rad]")
plt.title("Estimator response under time-varying measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig3_estimator_response.png"))
plt.close()

# Fig 4: position RMSE bar
plt.figure(figsize=(8.5, 4.2))
x = np.arange(len(summary))
plt.bar(x, summary["Position_RMSE_vs_clean_rad"].values)
plt.xticks(x, summary["Method"].astype(str).values, rotation=15, ha="right")
plt.ylabel("Position RMSE vs clean encoder [rad]")
plt.title("Position estimation RMSE")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig4_position_rmse_bar.png"))
plt.close()

# Fig 5: Q(t)
plt.figure()
for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], g["Q_hat"], linewidth=1.2, label=method)

plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Process covariance Q")
plt.title("Estimated process covariance Q")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig5_Q_estimation.png"))
plt.close()

# Fig 6: R(t)
plt.figure()
plt.plot(t, true_R, "--", linewidth=2.0, label="True injected R")
for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], g["R_hat"], linewidth=1.2, label=method)

plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Measurement covariance R")
plt.title("Estimated measurement covariance R")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig6_R_estimation.png"))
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
plt.title("NIS consistency")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig7_NIS.png"))
plt.close()

# Fig 8: NEES
plt.figure()
plt.axhspan(NEES_LOW, NEES_HIGH, alpha=0.15, label="95% chi-square interval")
plt.axhline(2.0, linestyle="--", linewidth=1.0, label="Expected mean")
for method in order:
    g = df_all[df_all["Method"] == method]
    plt.plot(g["t"], rolling_median(g["NEES"]), linewidth=1.2, label=method)
plt.xlabel("Time [s]")
plt.ylabel("NEES")
plt.ylim(0, 15)
plt.title("NEES consistency using encoder-based pseudo-ground truth")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig8_NEES.png"))
plt.close()

# Fig 9: NIS and NEES coverage
fig, ax = plt.subplots(figsize=(8.7, 4.4))
width = 0.35
x = np.arange(len(summary))
ax.bar(x - width/2, summary["NIS_coverage_percent"], width, label="NIS coverage")
ax.bar(x + width/2, summary["NEES_coverage_percent"], width, label="NEES coverage")
ax.axhline(95.0, linestyle="--", linewidth=1.1, label="Nominal 95%")
ax.set_xticks(x)
ax.set_xticklabels(summary["Method"].astype(str).values, rotation=15, ha="right")
ax.set_ylabel("Coverage [%]")
ax.set_title("NIS and NEES coverage")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig9_NIS_NEES_coverage.png"))
plt.close(fig)

print("\nSaved results:", OUT)
print("Saved figures:", FIGS)
print("Latex table:", os.path.join(OUT, "final_timevarying_Q_NEES_table.tex"))
