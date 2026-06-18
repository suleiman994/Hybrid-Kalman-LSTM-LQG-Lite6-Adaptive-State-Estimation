import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

RES = os.path.expanduser("~/lite6_real_lab/noise_5cases_results/all_5_noise_cases_summary.csv")
TS  = os.path.expanduser("~/lite6_real_lab/noise_5cases_results/all_5_noise_cases_timeseries.csv")

OUT = os.path.expanduser("~/lite6_real_lab/thesis_selected_noise_results")
FIGS = os.path.expanduser("~/lite6_real_lab/thesis_selected_noise_figs")

os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

summary = pd.read_csv(RES)
ts = pd.read_csv(TS)

# Main thesis case only
main_case = "C3 Impulse outliers"

main_summary = summary[summary["Scenario"] == main_case].copy()

# ترتيب الطرق
order = ["Static KF", "Sage-Husa KF", "Proposed LSTM-AKF"]
main_summary["Method"] = pd.Categorical(main_summary["Method"], categories=order, ordered=True)
main_summary = main_summary.sort_values("Method")

main_summary.to_csv(os.path.join(OUT, "main_impulse_outlier_summary.csv"), index=False)

# Latex table جاهز
cols = [
    "Method",
    "Noisy_measurement_RMSE_vs_clean_rad",
    "Estimation_RMSE_vs_clean_rad",
    "Denoising_gain",
    "Mean_NIS",
    "NIS_coverage_percent",
    "Mean_R"
]

latex_df = main_summary[cols].copy()
latex_df.columns = [
    "Method",
    "Noisy RMSE [rad]",
    "Est. RMSE [rad]",
    "Gain",
    "Mean NIS",
    "NIS Cov. [\\%]",
    "Mean $R$"
]

latex_path = os.path.join(OUT, "main_impulse_outlier_table.tex")
with open(latex_path, "w") as f:
    f.write(latex_df.to_latex(index=False, float_format="%.4g", escape=False))

print("\n=== MAIN THESIS CASE: IMPULSE OUTLIERS ===")
print(main_summary[cols])
print("\nSaved:", OUT)
print("Latex table:", latex_path)

# Style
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

# Data for main case
df = ts[ts["scenario"] == main_case].copy()

# Base clean/noisy
base = df[df["Method"] == "Static KF"].copy()

# Fig 1: clean/noisy/reference
plt.figure()
plt.plot(base["t"], base["q_ref_rel"], "--", linewidth=2.0, label="Reference")
plt.plot(base["t"], base["q_clean_rel"], linewidth=1.5, label="Clean encoder")
plt.plot(base["t"], base["q_noisy_rel"], linewidth=0.8, alpha=0.60, label="Noisy measurement with impulses")
plt.xlabel("Time [s]")
plt.ylabel("Joint-2 position [rad]")
plt.title("Real Lite6 trajectory with impulse measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig1_impulse_noise_signal.png"))
plt.close()

# Fig 2: estimator response
plt.figure()
plt.plot(base["t"], base["q_clean_rel"], "--", linewidth=2.0, label="Clean encoder")
plt.plot(base["t"], base["q_noisy_rel"], linewidth=0.8, alpha=0.35, label="Noisy measurement")

for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], g["qhat"], linewidth=1.2, label=method)

plt.xlabel("Time [s]")
plt.ylabel("Estimated joint-2 position [rad]")
plt.title("Estimator response under impulse measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig2_impulse_estimator_response.png"))
plt.close()

# Fig 3: estimation error
plt.figure()
for method in order:
    g = df[df["Method"] == method]
    plt.plot(g["t"], g["estimation_error_vs_clean"], linewidth=1.1, label=method)

plt.axhline(0, linestyle="--", linewidth=1.0)
plt.xlabel("Time [s]")
plt.ylabel("Estimation error vs clean encoder [rad]")
plt.title("Estimation error under impulse measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig3_impulse_estimation_error.png"))
plt.close()

# Fig 4: RMSE bar
plt.figure(figsize=(8.2, 4.2))
x = np.arange(len(main_summary))
plt.bar(x, main_summary["Estimation_RMSE_vs_clean_rad"].values)
plt.xticks(x, main_summary["Method"].astype(str).values, rotation=15, ha="right")
plt.ylabel("RMSE vs clean encoder [rad]")
plt.title("Estimator RMSE under impulse measurement noise")
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig4_impulse_rmse_bar.png"))
plt.close()

# Fig 5: NIS coverage bar
plt.figure(figsize=(8.2, 4.2))
plt.bar(x, main_summary["NIS_coverage_percent"].values)
plt.axhline(95, linestyle="--", linewidth=1.2, label="Nominal 95%")
plt.xticks(x, main_summary["Method"].astype(str).values, rotation=15, ha="right")
plt.ylabel("NIS coverage [%]")
plt.title("NIS coverage under impulse measurement noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig5_impulse_nis_coverage_bar.png"))
plt.close()

# Fig 6: LSTM Q/R
g = df[df["Method"] == "Proposed LSTM-AKF"]
plt.figure()
plt.plot(g["t"], g["Q_hat"], linewidth=1.3, label="Predicted Q")
plt.plot(g["t"], g["R_hat"], linewidth=1.3, label="Predicted R")
plt.yscale("log")
plt.xlabel("Time [s]")
plt.ylabel("Covariance")
plt.title("LSTM-AKF covariance prediction under impulse noise")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig6_impulse_lstm_covariance.png"))
plt.close()

print("Saved figures:", FIGS)
