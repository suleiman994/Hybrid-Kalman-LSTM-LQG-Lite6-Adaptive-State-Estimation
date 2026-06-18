import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Paths
# ============================================================
IN_TS = os.path.expanduser(
    "~/lite6_real_lab/final_timevarying_Q_NEES_results/final_timevarying_Q_NEES_timeseries.csv"
)

OUT = os.path.expanduser("~/lite6_real_lab/FINAL_THESIS_TIMEVARYING_RESULTS")
FIGS = os.path.expanduser("~/lite6_real_lab/FINAL_THESIS_TIMEVARYING_FIGS")

os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

df = pd.read_csv(IN_TS)

# ============================================================
# Chi-square intervals
# ============================================================
NIS_LOW = 0.00098
NIS_HIGH = 5.02389

NEES_LOW = 0.05064
NEES_HIGH = 7.37776

# ============================================================
# Keep final method names
# ============================================================
order = ["Static KF", "Sage-Husa KF", "Proposed LSTM-AKF"]

df = df[df["Method"].isin(order)].copy()
df["Method"] = pd.Categorical(df["Method"], categories=order, ordered=True)

# ============================================================
# Summary table
# ============================================================
noise_rmse = float(np.sqrt(np.mean(df[df["Method"] == "Static KF"]["noise"] ** 2)))

rows = []

for method, g in df.groupby("Method", observed=True):
    pos_rmse = float(np.sqrt(np.mean(g["estimation_error_q_vs_clean"] ** 2)))
    vel_rmse = float(np.sqrt(np.mean(g["estimation_error_qdot_vs_clean"] ** 2)))

    rows.append({
        "Method": method,
        "Noise_RMSE_rad": noise_rmse,
        "Position_RMSE_rad": pos_rmse,
        "Velocity_RMSE_rad_s": vel_rmse,
        "Denoising_gain": noise_rmse / max(pos_rmse, 1e-12),
        "Mean_NIS": float(g["NIS"].mean()),
        "NIS_coverage_percent": float(((g["NIS"] >= NIS_LOW) & (g["NIS"] <= NIS_HIGH)).mean() * 100),
        "Mean_NEES": float(g["NEES"].mean()),
        "NEES_coverage_percent": float(((g["NEES"] >= NEES_LOW) & (g["NEES"] <= NEES_HIGH)).mean() * 100),
        "Mean_Q": float(g["Q_hat"].mean()),
        "Mean_R": float(g["R_hat"].mean()),
        "Mean_P11": float(g["P11"].mean()),
        "Mean_P22": float(g["P22"].mean()),
    })

summary = pd.DataFrame(rows)
summary["Method"] = pd.Categorical(summary["Method"], categories=order, ordered=True)
summary = summary.sort_values("Method")

summary_path = os.path.join(OUT, "final_calibrated_timevarying_summary.csv")
summary.to_csv(summary_path, index=False)

# ============================================================
# LaTeX table
# ============================================================
latex_df = summary[[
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
]].copy()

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

latex_path = os.path.join(OUT, "final_calibrated_timevarying_table.tex")

with open(latex_path, "w") as f:
    f.write(latex_df.to_latex(index=False, float_format="%.4g", escape=False))

# ============================================================
# Print final summary
# ============================================================
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)

print("\n=== FINAL CALIBRATED TIME-VARYING RESULTS ===")
print(summary)
print("\nSaved summary:", summary_path)
print("Saved LaTeX table:", latex_path)

# ============================================================
# Plot style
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

base = df[df["Method"] == "Static KF"].copy()
t = base["t"].to_numpy()
q_ref = base["q_ref"].to_numpy()
q_clean = base["q_clean"].to_numpy()
q_noisy = base["q_noisy"].to_numpy()
sigma = base["sigma"].to_numpy()
true_R = base["true_R"].to_numpy()

# ============================================================
# Fig 1: noise sigma profile
# ============================================================
plt.figure()
plt.plot(t, sigma, linewidth=2.0)
plt.xlabel("Time [s]")
plt.ylabel("Noise standard deviation [rad]")
plt.title("Abrupt Time-Varying Measurement-Noise Profile")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_1_timevarying_noise_profile.png"))
plt.close()

# ============================================================
# Fig 2: clean/noisy signal
# ============================================================
plt.figure()
plt.plot(t, q_ref, "--", linewidth=2.0, label="Reference")
plt.plot(t, q_clean, linewidth=1.5, label="Clean encoder")
plt.plot(t, q_noisy, linewidth=0.75, alpha=0.55, label="Noisy measurement")
plt.xlabel("Time [s]")
plt.ylabel("Joint-2 position [rad]")
plt.title("Real Lite6 Trajectory with Time-Varying Measurement Noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_2_reference_clean_noisy.png"))
plt.close()

# ============================================================
# Fig 3: estimator response
# ============================================================
plt.figure()
plt.plot(t, q_clean, "--", linewidth=2.0, label="Clean encoder")
plt.plot(t, q_noisy, linewidth=0.75, alpha=0.30, label="Noisy measurement")

for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], g["qhat"], linewidth=1.25, label=method)

plt.xlabel("Time [s]")
plt.ylabel("Estimated joint-2 position [rad]")
plt.title("Estimator Response under Time-Varying Measurement Noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_3_estimator_response.png"))
plt.close()

# ============================================================
# Fig 4: position RMSE bar
# ============================================================
plt.figure(figsize=(8.5, 4.2))
x = np.arange(len(summary))
plt.bar(x, summary["Position_RMSE_rad"].values)
plt.xticks(x, summary["Method"].astype(str).values, rotation=15, ha="right")
plt.ylabel("Position RMSE vs clean encoder [rad]")
plt.title("Position Estimation RMSE")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_4_position_RMSE_bar.png"))
plt.close()

# ============================================================
# Fig 5: velocity RMSE bar
# ============================================================
plt.figure(figsize=(8.5, 4.2))
plt.bar(x, summary["Velocity_RMSE_rad_s"].values)
plt.xticks(x, summary["Method"].astype(str).values, rotation=15, ha="right")
plt.ylabel("Velocity RMSE vs pseudo-ground truth [rad/s]")
plt.title("Velocity Estimation RMSE")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_5_velocity_RMSE_bar.png"))
plt.close()

# ============================================================
# Fig 6: denoising gain
# ============================================================
plt.figure(figsize=(8.5, 4.2))
plt.bar(x, summary["Denoising_gain"].values)
plt.xticks(x, summary["Method"].astype(str).values, rotation=15, ha="right")
plt.ylabel("Denoising gain")
plt.title("Denoising Gain under Time-Varying Measurement Noise")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_6_denoising_gain_bar.png"))
plt.close()

# ============================================================
# Fig 7: Q estimation
# ============================================================
plt.figure()
for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], g["Q_hat"], linewidth=1.25, label=method)

plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Estimated process covariance Q")
plt.title("Process Covariance Q")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_7_Q_estimation.png"))
plt.close()

# ============================================================
# Fig 8: R estimation
# ============================================================
plt.figure()
plt.plot(t, true_R, "--", linewidth=2.0, label="Injected true R")

for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], g["R_hat"], linewidth=1.25, label=method)

plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Estimated measurement covariance R")
plt.title("Measurement Covariance R")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_8_R_estimation.png"))
plt.close()

# ============================================================
# Fig 9: NIS
# ============================================================
def rolling_median(x, win=121):
    return pd.Series(x).rolling(win, center=True, min_periods=1).median()

plt.figure()
plt.axhspan(NIS_LOW, NIS_HIGH, alpha=0.15, label="95% interval")
plt.axhline(1.0, linestyle="--", linewidth=1.1, label="Expected mean")

for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], rolling_median(g["NIS"]), linewidth=1.25, label=method)

plt.xlabel("Time [s]")
plt.ylabel("NIS")
plt.ylim(0, 10)
plt.title("NIS Consistency")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_9_NIS_consistency.png"))
plt.close()

# ============================================================
# Fig 10: NEES
# ============================================================
plt.figure()
plt.axhspan(NEES_LOW, NEES_HIGH, alpha=0.15, label="95% interval")
plt.axhline(2.0, linestyle="--", linewidth=1.1, label="Expected mean")

for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], rolling_median(g["NEES"]), linewidth=1.25, label=method)

plt.xlabel("Time [s]")
plt.ylabel("NEES")
plt.ylim(0, 15)
plt.title("NEES Consistency using Encoder-Based Pseudo-Ground Truth")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "Fig_10_NEES_consistency.png"))
plt.close()

# ============================================================
# Fig 11: NIS/NEES coverage
# ============================================================
fig, ax = plt.subplots(figsize=(8.7, 4.4))
width = 0.35
x = np.arange(len(summary))

ax.bar(x - width/2, summary["NIS_coverage_percent"], width, label="NIS coverage")
ax.bar(x + width/2, summary["NEES_coverage_percent"], width, label="NEES coverage")
ax.axhline(95.0, linestyle="--", linewidth=1.1, label="Nominal 95%")
ax.set_xticks(x)
ax.set_xticklabels(summary["Method"].astype(str).values, rotation=15, ha="right")
ax.set_ylabel("Coverage [%]")
ax.set_title("NIS and NEES Coverage")
ax.legend()

fig.tight_layout()
fig.savefig(os.path.join(FIGS, "Fig_11_NIS_NEES_coverage.png"))
plt.close(fig)

print("Saved final figures:", FIGS)
