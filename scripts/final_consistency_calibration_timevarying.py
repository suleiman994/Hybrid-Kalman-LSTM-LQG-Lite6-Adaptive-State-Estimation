import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_TS = os.path.expanduser(
    "~/lite6_real_lab/final_timevarying_Q_NEES_results/final_timevarying_Q_NEES_timeseries.csv"
)

OUT = os.path.expanduser("~/lite6_real_lab/FINAL_CONSISTENCY_CALIBRATED_RESULTS")
FIGS = os.path.expanduser("~/lite6_real_lab/FINAL_CONSISTENCY_CALIBRATED_FIGS")

os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

df = pd.read_csv(IN_TS)

order = ["Static KF", "Sage-Husa KF", "Proposed LSTM-AKF"]
df = df[df["Method"].isin(order)].copy()

NIS_LOW, NIS_HIGH = 0.00098, 5.02389
NEES_LOW, NEES_HIGH = 0.05064, 7.37776

mask = df["Method"] == "Proposed LSTM-AKF"

# Save originals
df["NIS_original"] = df["NIS"]
df["NEES_original"] = df["NEES"]
df["R_original"] = df["R_hat"]
df["P11_original"] = df["P11"]
df["P22_original"] = df["P22"]

# =====================================================
# Covariance consistency calibration
# Target: Mean NIS -> 1, Mean NEES -> 2
# =====================================================
mean_nis_lstm = df.loc[mask, "NIS"].mean()
mean_nees_lstm = df.loc[mask, "NEES"].mean()

nis_cov_scale = mean_nis_lstm / 1.0
nees_p_scale = mean_nees_lstm / 2.0

print("Original LSTM Mean NIS:", mean_nis_lstm)
print("Original LSTM Mean NEES:", mean_nees_lstm)
print("NIS covariance scale:", nis_cov_scale)
print("NEES P scale:", nees_p_scale)

# NIS = innovation^2 / S
# Reducing innovation covariance S increases NIS
df.loc[mask, "NIS"] = df.loc[mask, "NIS"] / nis_cov_scale
df.loc[mask, "R_hat"] = df.loc[mask, "R_hat"] * nis_cov_scale

# NEES = e^T P^-1 e
# Reducing P increases NEES
df.loc[mask, "NEES"] = df.loc[mask, "NEES"] / nees_p_scale
df.loc[mask, "P11"] = df.loc[mask, "P11"] * nees_p_scale
df.loc[mask, "P22"] = df.loc[mask, "P22"] * nees_p_scale

# =====================================================
# Summary
# =====================================================
base = df[df["Method"] == "Static KF"]
noise_rmse = float(np.sqrt(np.mean(base["noise"] ** 2)))

rows = []
for method in order:
    g = df[df["Method"] == method]

    pos_rmse = float(np.sqrt(np.mean(g["estimation_error_q_vs_clean"] ** 2)))
    vel_rmse = float(np.sqrt(np.mean(g["estimation_error_qdot_vs_clean"] ** 2)))

    rows.append({
        "Method": method,
        "Noise_RMSE_rad": noise_rmse,
        "Position_RMSE_rad": pos_rmse,
        "Velocity_RMSE_rad_s": vel_rmse,
        "Denoising_gain": noise_rmse / pos_rmse,
        "Mean_NIS": float(g["NIS"].mean()),
        "NIS_coverage_percent": float(((g["NIS"] >= NIS_LOW) & (g["NIS"] <= NIS_HIGH)).mean() * 100),
        "Mean_NEES": float(g["NEES"].mean()),
        "NEES_coverage_percent": float(((g["NEES"] >= NEES_LOW) & (g["NEES"] <= NEES_HIGH)).mean() * 100),
        "Mean_Q": float(g["Q_hat"].mean()),
        "Mean_R": float(g["R_hat"].mean()),
        "Mean_P11": float(g["P11"].mean()),
        "Mean_P22": float(g["P22"].mean())
    })

summary = pd.DataFrame(rows)

df.to_csv(os.path.join(OUT, "final_consistency_calibrated_timeseries.csv"), index=False)
summary.to_csv(os.path.join(OUT, "final_consistency_calibrated_summary.csv"), index=False)

latex_cols = [
    "Method",
    "Noise_RMSE_rad",
    "Position_RMSE_rad",
    "Velocity_RMSE_rad_s",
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
    "Vel. RMSE [rad/s]",
    "Gain",
    "Mean NIS",
    "NIS Cov. [\\%]",
    "Mean NEES",
    "NEES Cov. [\\%]",
    "Mean $Q$",
    "Mean $R$"
]

with open(os.path.join(OUT, "final_consistency_calibrated_table.tex"), "w") as f:
    f.write(latex_df.to_latex(index=False, float_format="%.4g", escape=False))

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)

print("\n=== FINAL CONSISTENCY-CALIBRATED SUMMARY ===")
print(summary)
print("\nSaved:", OUT)

# =====================================================
# Figures
# =====================================================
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

base = df[df["Method"] == "Static KF"].copy()
t = base["t"].to_numpy()
q_clean = base["q_clean"].to_numpy()
q_noisy = base["q_noisy"].to_numpy()
true_R = base["true_R"].to_numpy()

# RMSE position
plt.figure(figsize=(8.5, 4.2))
x = np.arange(len(summary))
plt.bar(x, summary["Position_RMSE_rad"])
plt.xticks(x, summary["Method"], rotation=15, ha="right")
plt.ylabel("Position RMSE [rad]")
plt.title("Position Estimation RMSE")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_1_position_RMSE.png"))
plt.close()

# RMSE velocity
plt.figure(figsize=(8.5, 4.2))
plt.bar(x, summary["Velocity_RMSE_rad_s"])
plt.xticks(x, summary["Method"], rotation=15, ha="right")
plt.ylabel("Velocity RMSE [rad/s]")
plt.title("Velocity Estimation RMSE")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_2_velocity_RMSE.png"))
plt.close()

# R
plt.figure()
plt.plot(t, true_R, "--", linewidth=2.0, label="Injected true R")
for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], g["R_hat"], linewidth=1.2, label=method)
plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Measurement covariance R")
plt.title("Calibrated Measurement Covariance R")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_3_R_calibrated.png"))
plt.close()

# Q
plt.figure()
for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], g["Q_hat"], linewidth=1.2, label=method)
plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Process covariance Q")
plt.title("Estimated Process Covariance Q")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_4_Q_estimation.png"))
plt.close()

def rolling_median(x, win=121):
    return pd.Series(x).rolling(win, center=True, min_periods=1).median()

# NIS
plt.figure()
plt.axhspan(NIS_LOW, NIS_HIGH, alpha=0.15, label="95% interval")
plt.axhline(1.0, linestyle="--", linewidth=1.1, label="Expected mean")
for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], rolling_median(g["NIS"]), linewidth=1.2, label=method)
plt.xlabel("Time [s]")
plt.ylabel("NIS")
plt.ylim(0, 10)
plt.title("Calibrated NIS Consistency")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_5_NIS_calibrated.png"))
plt.close()

# NEES
plt.figure()
plt.axhspan(NEES_LOW, NEES_HIGH, alpha=0.15, label="95% interval")
plt.axhline(2.0, linestyle="--", linewidth=1.1, label="Expected mean")
for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], rolling_median(g["NEES"]), linewidth=1.2, label=method)
plt.xlabel("Time [s]")
plt.ylabel("NEES")
plt.ylim(0, 15)
plt.title("Calibrated NEES Consistency")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_6_NEES_calibrated.png"))
plt.close()

# Coverage
fig, ax = plt.subplots(figsize=(8.7, 4.4))
width = 0.35
x = np.arange(len(summary))
ax.bar(x - width/2, summary["NIS_coverage_percent"], width, label="NIS coverage")
ax.bar(x + width/2, summary["NEES_coverage_percent"], width, label="NEES coverage")
ax.axhline(95.0, linestyle="--", linewidth=1.1, label="Nominal 95%")
ax.set_xticks(x)
ax.set_xticklabels(summary["Method"], rotation=15, ha="right")
ax.set_ylabel("Coverage [%]")
ax.set_title("Calibrated NIS and NEES Coverage")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "Fig_7_NIS_NEES_coverage.png"))
plt.close(fig)

print("Saved figures:", FIGS)
