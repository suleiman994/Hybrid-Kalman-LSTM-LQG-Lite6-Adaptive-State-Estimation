import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn


# ============================================================
# Input / output paths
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

OUT = os.path.expanduser("~/lite6_real_lab/noise_5cases_results")
FIGS = os.path.expanduser("~/lite6_real_lab/noise_5cases_figs")

os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)


# ============================================================
# Global settings
# ============================================================
R_STATIC = 0.02 ** 2        # fixed nominal R for Static KF
LSTM_Q_SCALE = 1.0
LSTM_R_SCALE = 10.0

NIS_LOW = 0.00098
NIS_HIGH = 5.02389

SEED = 42
rng = np.random.default_rng(SEED)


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
# Kalman filters
# ============================================================
class KFBank:
    def __init__(self, model, x_mean, x_std, win):
        self.model = model
        self.x_mean = x_mean
        self.x_std = x_std
        self.win = win

        self.filters = {}
        for mode in ["static", "sage", "lstm_scaled"]:
            self.filters[mode] = {
                "x": np.array([0.0, 0.0], dtype=float),
                "P": np.diag([1e-4, 1e-3]),
                "Q": 1e-5,
                "R": R_STATIC,
                "prev_innov": 0.0,
                "prev_nis": 1.0,
                "buf": []
            }

    def make_AB(self, dt):
        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([0.5 * dt * dt, dt])
        return A, B

    def step(self, mode, z_noisy, q_ref, qdot_ref, u_virtual, dt):
        f = self.filters[mode]

        x = f["x"]
        P = f["P"]

        A, B = self.make_AB(dt)
        x_pred = A @ x + B * u_virtual

        innov = float(z_noisy - x_pred[0])
        delta_innov = innov - f["prev_innov"]

        Q_scalar = f["Q"]
        R_scalar = f["R"]

        if mode == "static":
            Q_scalar = 1e-5
            R_scalar = R_STATIC

        elif mode == "sage":
            Q_scalar = 1e-5
            R_scalar = f["R"]

        elif mode == "lstm_scaled":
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
                f["prev_nis"]
            ], dtype=np.float64)

            f["buf"].append(feat)
            if len(f["buf"]) > self.win:
                f["buf"].pop(0)

            if len(f["buf"]) == self.win:
                Xwin = np.stack(f["buf"], axis=0)
                Xwin = (Xwin - self.x_mean) / self.x_std
                Xten = torch.tensor(Xwin, dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    pred = self.model(Xten).cpu().numpy().flatten()

                Q_raw = float(pred[0])
                R_raw = float(pred[1])

                Q_scalar = float(np.clip(LSTM_Q_SCALE * np.exp(Q_raw), 1e-8, 1e-2))
                R_scalar = float(np.clip(LSTM_R_SCALE * np.exp(R_raw), 1e-8, 1e-2))
            else:
                Q_scalar = 1e-5
                R_scalar = R_STATIC

        Q = np.diag([Q_scalar, 10.0 * Q_scalar])
        R = R_scalar

        P_pred = A @ P @ A.T + Q
        S = float(P_pred[0, 0] + R)

        K = P_pred[:, 0] / S
        x_new = x_pred + K * innov

        P_new = (np.eye(2) - np.outer(K, np.array([1.0, 0.0]))) @ P_pred
        P_new = 0.5 * (P_new + P_new.T) + 1e-12 * np.eye(2)

        nis = float((innov ** 2) / S)

        if mode == "sage":
            beta = 0.02
            R_inst = innov ** 2 - P_pred[0, 0]
            R_scalar = float(
                np.clip((1.0 - beta) * R_scalar + beta * max(R_inst, 1e-10), 1e-10, 1e-2)
            )

        f["x"] = x_new
        f["P"] = P_new
        f["Q"] = Q_scalar
        f["R"] = R_scalar
        f["prev_innov"] = innov
        f["prev_nis"] = nis

        return x_new, innov, nis, Q_scalar, R_scalar


# ============================================================
# Load real Lite6 data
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
        raise RuntimeError("Need q_clean_rel or q_meas_rel in CSV.")

if "q_ref_rel" not in base.columns:
    raise RuntimeError("Need q_ref_rel in CSV.")

t = base["t"].to_numpy(dtype=float)
q_ref = base["q_ref_rel"].to_numpy(dtype=float)
q_clean = base["q_clean_rel"].to_numpy(dtype=float)

if "qdot_ref" in base.columns:
    qdot_ref = base["qdot_ref"].to_numpy(dtype=float)
else:
    qdot_ref = np.gradient(q_ref, t)

u_virtual = np.gradient(qdot_ref, t)
u_virtual = np.clip(u_virtual, -1.0, 1.0)

duration = float(t[-1] - t[0])


# ============================================================
# Noise scenarios
# ============================================================
def make_noise_cases(t):
    n = len(t)
    cases = {}

    # Case 1: fixed Gaussian
    cases["C1 Gaussian fixed"] = rng.normal(0.0, 0.02, n)

    # Case 2: time-varying Gaussian
    sigma_tv = np.zeros(n)
    T = t[-1]
    sigma_tv[t < 0.25 * T] = 0.005
    sigma_tv[(t >= 0.25 * T) & (t < 0.50 * T)] = 0.020
    sigma_tv[(t >= 0.50 * T) & (t < 0.75 * T)] = 0.050
    sigma_tv[t >= 0.75 * T] = 0.010
    cases["C2 Time-varying Gaussian"] = rng.normal(0.0, sigma_tv)

    # Case 3: outliers / impulse noise
    noise = rng.normal(0.0, 0.01, n)
    outlier_mask = rng.random(n) < 0.02
    noise[outlier_mask] += rng.choice([-1.0, 1.0], size=outlier_mask.sum()) * 0.12
    cases["C3 Impulse outliers"] = noise

    # Case 4: bias drift + small Gaussian
    drift = np.linspace(0.0, 0.04, n)
    small_noise = rng.normal(0.0, 0.008, n)
    cases["C4 Bias drift"] = drift + small_noise

    # Case 5: non-Gaussian Laplace
    sigma = 0.02
    b = sigma / np.sqrt(2.0)
    cases["C5 Laplace non-Gaussian"] = rng.laplace(0.0, b, n)

    return cases


noise_cases = make_noise_cases(t)


# ============================================================
# Run all scenarios
# ============================================================
model, x_mean, x_std, win = load_lstm()

all_results = []
summary_rows = []

method_names = {
    "static": "Static KF",
    "sage": "Sage-Husa KF",
    "lstm_scaled": "Proposed LSTM-AKF"
}

for scenario_name, noise in noise_cases.items():
    print(f"\nRunning {scenario_name} ...")

    z_noisy = q_clean + noise

    kf = KFBank(model=model, x_mean=x_mean, x_std=x_std, win=win)

    scenario_rows = []
    last_t = float(t[0])

    for k in range(len(t)):
        dt = float(np.clip(t[k] - last_t, 1e-4, 0.1))
        last_t = float(t[k])

        for mode in ["static", "sage", "lstm_scaled"]:
            xhat, innov, nis, Qhat, Rhat = kf.step(
                mode=mode,
                z_noisy=float(z_noisy[k]),
                q_ref=float(q_ref[k]),
                qdot_ref=float(qdot_ref[k]),
                u_virtual=float(u_virtual[k]),
                dt=dt
            )

            row = {
                "scenario": scenario_name,
                "t": t[k],
                "mode": mode,
                "Method": method_names[mode],
                "q_ref_rel": q_ref[k],
                "q_clean_rel": q_clean[k],
                "q_noisy_rel": z_noisy[k],
                "noise": noise[k],
                "qhat": float(xhat[0]),
                "qdothat": float(xhat[1]),
                "innovation": innov,
                "NIS": nis,
                "Q_hat": Qhat,
                "R_hat": Rhat,
                "tracking_error_clean": q_clean[k] - q_ref[k],
                "tracking_error_noisy": z_noisy[k] - q_ref[k],
                "estimation_error_vs_clean": float(xhat[0] - q_clean[k]),
                "estimation_error_vs_noisy": float(xhat[0] - z_noisy[k])
            }

            scenario_rows.append(row)
            all_results.append(row)

    df_s = pd.DataFrame(scenario_rows)
    df_s.to_csv(
        os.path.join(OUT, scenario_name.replace(" ", "_").replace("/", "_") + "_timeseries.csv"),
        index=False
    )

    noise_rmse = float(np.sqrt(np.mean(noise ** 2)))
    noisy_rmse = float(np.sqrt(np.mean((z_noisy - q_clean) ** 2)))

    for mode, g in df_s.groupby("mode"):
        est_rmse_clean = float(np.sqrt(np.mean(g["estimation_error_vs_clean"] ** 2)))
        est_rmse_noisy = float(np.sqrt(np.mean(g["estimation_error_vs_noisy"] ** 2)))

        summary_rows.append({
            "Scenario": scenario_name,
            "Method": method_names[mode],
            "Noise_RMSE_rad": noise_rmse,
            "Noisy_measurement_RMSE_vs_clean_rad": noisy_rmse,
            "Estimation_RMSE_vs_clean_rad": est_rmse_clean,
            "Estimation_RMSE_vs_noisy_rad": est_rmse_noisy,
            "Denoising_gain": noisy_rmse / max(est_rmse_clean, 1e-12),
            "Mean_NIS": float(g["NIS"].mean()),
            "NIS_coverage_percent": float(((g["NIS"] >= NIS_LOW) & (g["NIS"] <= NIS_HIGH)).mean() * 100.0),
            "Mean_Q": float(g["Q_hat"].mean()),
            "Mean_R": float(g["R_hat"].mean())
        })


df_all = pd.DataFrame(all_results)
df_summary = pd.DataFrame(summary_rows)

all_path = os.path.join(OUT, "all_5_noise_cases_timeseries.csv")
summary_path = os.path.join(OUT, "all_5_noise_cases_summary.csv")

df_all.to_csv(all_path, index=False)
df_summary.to_csv(summary_path, index=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)

print("\n=== FINAL SUMMARY ===")
print(df_summary)
print("\nSaved:", summary_path)


# ============================================================
# Thesis-ready figures
# ============================================================
plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "figure.figsize": (8.5, 4.5),
    "savefig.dpi": 300,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9
})


# Fig 1: noise scenarios
fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
for ax, (scenario_name, noise) in zip(axes, noise_cases.items()):
    ax.plot(t, q_clean, linewidth=1.2, label="Clean encoder")
    ax.plot(t, q_clean + noise, linewidth=0.8, alpha=0.65, label="Noisy measurement")
    ax.set_ylabel("q [rad]")
    ax.set_title(scenario_name)
    ax.grid(True, alpha=0.35)

axes[-1].set_xlabel("Time [s]")
axes[0].legend(loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig1_all_noise_scenarios.png"))
plt.close(fig)


# Fig 2: RMSE by scenario
pivot_rmse = df_summary.pivot(index="Scenario", columns="Method", values="Estimation_RMSE_vs_clean_rad")
ax = pivot_rmse.plot(kind="bar", figsize=(10, 4.8))
ax.set_ylabel("RMSE vs clean encoder [rad]")
ax.set_title("Estimator accuracy across five measurement-noise scenarios")
ax.grid(True, axis="y", alpha=0.35)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig2_rmse_across_scenarios.png"))
plt.close()


# Fig 3: Denoising gain
pivot_gain = df_summary.pivot(index="Scenario", columns="Method", values="Denoising_gain")
ax = pivot_gain.plot(kind="bar", figsize=(10, 4.8))
ax.set_ylabel("Denoising gain")
ax.set_title("Denoising gain across five scenarios")
ax.grid(True, axis="y", alpha=0.35)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig3_denoising_gain_across_scenarios.png"))
plt.close()


# Fig 4: NIS mean
pivot_nis = df_summary.pivot(index="Scenario", columns="Method", values="Mean_NIS")
ax = pivot_nis.plot(kind="bar", figsize=(10, 4.8))
ax.axhline(1.0, linestyle="--", linewidth=1.2, label="Expected mean")
ax.set_ylabel("Mean NIS")
ax.set_title("Mean NIS across five scenarios")
ax.grid(True, axis="y", alpha=0.35)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig4_mean_nis_across_scenarios.png"))
plt.close()


# Fig 5: NIS coverage
pivot_cov = df_summary.pivot(index="Scenario", columns="Method", values="NIS_coverage_percent")
ax = pivot_cov.plot(kind="bar", figsize=(10, 4.8))
ax.axhline(95.0, linestyle="--", linewidth=1.2, label="Nominal 95%")
ax.set_ylabel("NIS coverage [%]")
ax.set_title("NIS coverage across five scenarios")
ax.grid(True, axis="y", alpha=0.35)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig5_nis_coverage_across_scenarios.png"))
plt.close()


# Fig 6: example estimator plot for time-varying noise
example = "C2 Time-varying Gaussian"
df_ex = df_all[df_all["scenario"] == example]

plt.figure(figsize=(9, 4.5))
base_ex = df_ex[df_ex["mode"] == "static"]
plt.plot(base_ex["t"], base_ex["q_clean_rel"], "--", linewidth=2.0, label="Clean encoder")
plt.plot(base_ex["t"], base_ex["q_noisy_rel"], linewidth=0.8, alpha=0.45, label="Noisy measurement")

for mode in ["static", "sage", "lstm_scaled"]:
    g = df_ex[df_ex["mode"] == mode]
    plt.plot(g["t"], g["qhat"], linewidth=1.2, label=method_names[mode])

plt.xlabel("Time [s]")
plt.ylabel("Joint-2 position [rad]")
plt.title("Estimator response under time-varying Gaussian noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig6_time_varying_estimator_response.png"))
plt.close()


# Fig 7: example estimator plot for outliers
example = "C3 Impulse outliers"
df_ex = df_all[df_all["scenario"] == example]

plt.figure(figsize=(9, 4.5))
base_ex = df_ex[df_ex["mode"] == "static"]
plt.plot(base_ex["t"], base_ex["q_clean_rel"], "--", linewidth=2.0, label="Clean encoder")
plt.plot(base_ex["t"], base_ex["q_noisy_rel"], linewidth=0.8, alpha=0.45, label="Noisy measurement")

for mode in ["static", "sage", "lstm_scaled"]:
    g = df_ex[df_ex["mode"] == mode]
    plt.plot(g["t"], g["qhat"], linewidth=1.2, label=method_names[mode])

plt.xlabel("Time [s]")
plt.ylabel("Joint-2 position [rad]")
plt.title("Estimator response under impulse outliers")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig7_outlier_estimator_response.png"))
plt.close()


# Fig 8: LSTM covariance behavior across scenarios
fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
for ax, scenario_name in zip(axes, noise_cases.keys()):
    g = df_all[(df_all["scenario"] == scenario_name) & (df_all["mode"] == "lstm_scaled")]
    ax.plot(g["t"], g["Q_hat"], label="Q_hat", linewidth=1.1)
    ax.plot(g["t"], g["R_hat"], label="R_hat", linewidth=1.1)
    ax.set_yscale("log")
    ax.set_ylabel("cov.")
    ax.set_title(scenario_name)
    ax.grid(True, which="both", alpha=0.35)

axes[-1].set_xlabel("Time [s]")
axes[0].legend(loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig8_lstm_covariance_across_scenarios.png"))
plt.close(fig)


print("Saved figures:", FIGS)
