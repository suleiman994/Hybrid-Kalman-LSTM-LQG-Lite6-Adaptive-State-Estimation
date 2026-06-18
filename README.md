# Hybrid Kalman-LSTM-LQG Lite6 Adaptive State Estimation

This repository contains the code, selected data, trained model, result tables, figures, and documentation for a thesis project on adaptive state estimation and closed-loop control of a robotic manipulator joint.

The project investigates a hybrid **Kalman-LSTM adaptive filtering** method integrated with an **LQG control structure** for the UFactory Lite6 robotic manipulator. The main goal is to improve joint-state estimation and control behavior under time-varying, non-stationary, and non-Gaussian measurement noise.

---

## 1. Project Motivation

Robotic control systems require accurate and reliable state estimates. In a robotic manipulator joint, the controller usually needs joint position and joint velocity. However, in practical systems, the measured joint position can be noisy, and the velocity is often not directly measured or must be estimated.

A classical Kalman Filter performs well when the process-noise covariance `Q` and measurement-noise covariance `R` are correctly selected. In real systems, these covariance values are difficult to tune and may change over time.

This project studies the following question:

```text
Can an LSTM neural network predict adaptive covariance information
and improve Kalman filtering and LQG control under time-varying noise?
```

The LSTM does **not** replace the Kalman Filter or the LQG controller. Instead, it predicts adaptive covariance values used inside the Kalman recursion.

---

## 2. Main Idea

The proposed structure combines model-based estimation and learning-based covariance prediction.

```text
Joint measurement
        ↓
Feature extraction
        ↓
LSTM covariance predictor
        ↓
Predicted Q_hat and R_hat
        ↓
Adaptive Kalman Filter
        ↓
Estimated joint position and velocity
        ↓
LQG controller
        ↓
Control input
        ↓
Lite6 joint motion
```

The main idea is that the LSTM helps the Kalman Filter adapt to changing noise conditions by predicting suitable covariance values.

---

## 3. System Architecture

```mermaid
flowchart TD
    A[Joint reference trajectory] --> B[Lite6 joint motion]
    B --> C[Joint position measurement]
    C --> D[Noisy measurement signal]

    D --> E[Feature extraction]
    E --> F[LSTM covariance predictor]

    F --> G[Predicted Q_hat]
    F --> H[Predicted R_hat]

    G --> I[Adaptive Kalman Filter]
    H --> I
    D --> I

    I --> J[Estimated state x_hat]
    J --> K[LQG controller]
    K --> L[Control input u]
    L --> B

    I --> M[Estimation metrics]
    K --> N[Control metrics]

    M --> O[RMSE, NIS, NEES, coverage]
    N --> P[Tracking error and control effort]
```

---

## 4. Main Contributions

This project contributes a structured experimental framework for evaluating adaptive covariance estimation in a robotic control context.

The repository includes:

* Classical Kalman Filter baseline
* Sage-Husa adaptive Kalman baseline
* LSTM-based adaptive covariance prediction
* Hybrid Kalman-LSTM filtering
* LQG closed-loop control
* Offline validation under multiple noise levels
* Online ROS 2 closed-loop validation
* Generalization tests
* Replay-based real Lite6 validation
* NIS and NEES consistency analysis
* Result tables and thesis figures
* Sample datasets and trained LSTM model

---

## 5. Robot and State Model

The experimental focus is on **Joint 2** of the UFactory Lite6 robotic manipulator.

A reduced joint-level state is used:

```text
x_k = [q_k, q_dot_k]^T
```

where:

```text
q_k     = joint position
q_dot_k = joint velocity
```

The measurement is the joint position:

```text
z_k = q_k + v_k
```

The discrete-time state-space model is:

```text
x_{k+1} = A x_k + B u_k + w_k
z_k     = H x_k + v_k
```

where:

```text
x_k = state vector
u_k = control input
z_k = measured joint position
w_k = process noise
v_k = measurement noise
Q_k = process-noise covariance
R_k = measurement-noise covariance
```

The main challenge is that `Q_k` and `R_k` are not always constant in real robotic systems.

---

## 6. Kalman Filter Background

The Kalman Filter estimates the system state recursively using prediction and correction.

### 6.1 Prediction

```text
x_hat_minus = A x_hat + B u
P_minus     = A P A^T + Q
```

### 6.2 Innovation

```text
nu = z - H x_hat_minus
S  = H P_minus H^T + R
```

### 6.3 Kalman Gain

```text
K = P_minus H^T S^{-1}
```

### 6.4 Correction

```text
x_hat = x_hat_minus + K nu
```

### 6.5 Joseph Covariance Update

```text
P = (I - K H) P_minus (I - K H)^T + K R K^T
```

The quality of the Kalman estimate depends strongly on the covariance matrices `Q` and `R`.

---

## 7. LSTM Adaptive Covariance Prediction

The LSTM is trained to predict adaptive covariance information from recent measurement and estimation history.

The LSTM input contains time-series features, and the output is adaptive covariance information:

```text
LSTM input  → recent signal/filter history
LSTM output → Q_hat_k and R_hat_k
```

These predicted covariance values are used inside the Kalman Filter.

The purpose is:

```text
Time-varying noise  →  LSTM detects changing uncertainty
                    →  Q_hat and R_hat adapt
                    →  Kalman Filter becomes more robust
```

The LSTM acts as a covariance predictor, not as a direct controller.

---

## 8. LQG Control

LQG combines:

```text
LQR control + Kalman state estimation
```

The LQG controller uses the estimated state:

```text
u_k = -K_lqr x_hat_k
```

Therefore, if the state estimate improves, the feedback control input can also become more reliable.

In this project, the LQG structure is used to evaluate whether adaptive covariance estimation improves not only offline filtering accuracy, but also closed-loop control behavior.

---

## 9. Why Hybrid Kalman-LSTM?

A pure Kalman Filter is transparent and mathematically structured, but it needs good covariance tuning.

A pure neural network may learn complex patterns, but it does not naturally provide the same transparent recursive estimation structure.

The hybrid approach uses both:

```text
Kalman Filter:
    model-based recursive estimator

LSTM:
    data-driven adaptive covariance predictor

LQG:
    model-based feedback controller
```

This keeps the estimator and controller interpretable while allowing data-driven adaptation to time-varying uncertainty.

---

## 10. Repository Structure

```text
Hybrid-Kalman-LSTM-LQG-Lite6-Adaptive-State-Estimation/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── scripts/
│   ├── run_20level_offline_pipeline.py
│   ├── run_kf_baseline.py
│   ├── run_sage_husa_baseline.py
│   ├── train_lstm_qr.py
│   ├── online_lqg_joint2.py
│   ├── online_lstm_kf_joint2.py
│   ├── replay_lite6_5_noise_cases.py
│   └── ...
│
├── models/
│   └── lstm_qr.pt
│
├── data/
│   └── sample/
│       ├── joint2_slow_from_sim.csv
│       ├── lite6_joint2_motion.csv
│       └── lite6_joint2_test.csv
│
├── results/
│   ├── tables/
│   └── figures/
│       ├── offline_validation/
│       ├── online_closed_loop/
│       ├── generalization/
│       ├── replay_real_lite6/
│       └── architecture/
│
└── docs/
    ├── methodology.md
    ├── results_summary.md
    └── repository_structure.md
```

---

## 11. Repository Contents

The current repository contains:

```text
22 scripts
9 result tables
29 figures
1 trained LSTM model
3 sample data files
```

Large raw datasets, ROS 2 build folders, install folders, logs, virtual environments, and temporary files are intentionally excluded.

---

## 12. Sample Data

The repository includes selected sample data files:

```text
data/sample/joint2_slow_from_sim.csv
data/sample/lite6_joint2_motion.csv
data/sample/lite6_joint2_test.csv
```

These files are included only as small examples. Full raw experimental data is not included to keep the repository clean and lightweight.

---

## 13. Trained Model

The trained LSTM covariance model is included here:

```text
models/lstm_qr.pt
```

This model was used for adaptive covariance prediction in the Kalman-LSTM experiments.

---

## 14. Offline Validation

Offline validation evaluates estimator behavior under multiple noise levels and compares:

```text
Static Kalman Filter
Sage-Husa Adaptive Kalman Filter
LSTM Adaptive Kalman Filter
```

### 14.1 Noise Profile

![Offline Noise Profile](results/figures/offline_validation/noise_20levels.png)

### 14.2 Training and Validation Loss

![Training Validation Loss](results/figures/offline_validation/training_validation_loss.png)

### 14.3 Position Estimation Comparison

![Position Comparison](results/figures/offline_validation/position_comparison_three_methods.png)

### 14.4 NIS Consistency

![Offline NIS](results/figures/offline_validation/offline_nis_three_methods.png)

### 14.5 NEES Consistency

![Offline NEES](results/figures/offline_validation/offline_nees_three_methods.png)

### 14.6 Adaptive Q/R Behavior

![Q/R Adaptation](results/figures/offline_validation/offline_qr_adaptation_vs_noise.png)

---

## 15. Offline Result Tables

The offline result tables are included in:

```text
results/tables/offline_comparison_table.csv
results/tables/offline_all_results.csv
results/tables/offline_sage_husa_results.csv
```

These tables summarize estimation accuracy, consistency, and comparison between the tested filters.

---

## 16. Online ROS 2 Closed-Loop Validation

The online validation evaluates the estimators inside a closed-loop LQG control structure.

The tested methods include:

```text
Static Kalman-LQG
Sage-Husa Adaptive Kalman-LQG
LSTM Adaptive Kalman-LQG
```

### 16.1 Online Tracking

![Online Tracking](results/figures/online_closed_loop/online_lqg_three_tracking.png)

### 16.2 Control Input

![Online Control Input](results/figures/online_closed_loop/online_lqg_three_control_input.png)

### 16.3 Online NIS

![Online NIS](results/figures/online_closed_loop/online_lqg_three_NIS.png)

### 16.4 Online NEES

![Online NEES](results/figures/online_closed_loop/online_lqg_three_NEES.png)

### 16.5 Online Q Adaptation

![Online Q Adaptation](results/figures/online_closed_loop/online_lqg_three_Q_log_final.png)

### 16.6 Online R Adaptation

![Online R Adaptation](results/figures/online_closed_loop/online_lqg_three_R_log_final.png)

---

## 17. Online Result Tables

The online closed-loop result tables are included in:

```text
results/tables/online_lqg_final_summary.csv
results/tables/online_lqg_three_methods_summary.csv
results/tables/online_lqg_four_methods_summary.csv
```

These tables summarize closed-loop tracking behavior, control input, and consistency metrics.

---

## 18. Generalization Tests

The generalization tests evaluate whether the estimator remains consistent under scenarios different from the training condition.

The tested cases include:

```text
G1: multisine reference
G2: abrupt noise
G3: different random seed
```

### 18.1 G1 Multisine NIS

![G1 Multisine NIS](results/figures/generalization/G1_multisine_NIS_clean.png)

### 18.2 G1 Multisine NEES

![G1 Multisine NEES](results/figures/generalization/G1_multisine_NEES_clean.png)

### 18.3 G2 Abrupt Noise NIS

![G2 Abrupt Noise NIS](results/figures/generalization/G2_abrupt_noise_NIS_clean.png)

### 18.4 G2 Abrupt Noise NEES

![G2 Abrupt Noise NEES](results/figures/generalization/G2_abrupt_noise_NEES_clean.png)

### 18.5 G3 Seed Test NIS

![G3 Seed NIS](results/figures/generalization/G3_seed42_NIS_clean.png)

### 18.6 G3 Seed Test NEES

![G3 Seed NEES](results/figures/generalization/G3_seed42_NEES_clean.png)

---

## 19. Replay-Based Real Lite6 Validation

Replay validation uses recorded Lite6 joint measurements and evaluates the estimator under time-varying noise conditions.

This part connects the simulation-based estimator to real robotic data.

### 19.1 Time-Varying Noise Profile

![Time-Varying Noise Profile](results/figures/replay_real_lite6/Fig_1_timevarying_noise_profile.png)

### 19.2 Reference, Clean Signal, and Noisy Signal

![Reference Clean Noisy](results/figures/replay_real_lite6/Fig_2_reference_clean_noisy.png)

### 19.3 Estimator Response

![Estimator Response](results/figures/replay_real_lite6/Fig_3_estimator_response.png)

### 19.4 Position RMSE

![Position RMSE](results/figures/replay_real_lite6/Fig_4_position_RMSE_bar.png)

### 19.5 Velocity RMSE

![Velocity RMSE](results/figures/replay_real_lite6/Fig_5_velocity_RMSE_bar.png)

### 19.6 Denoising Gain

![Denoising Gain](results/figures/replay_real_lite6/Fig_6_denoising_gain_bar.png)

### 19.7 Q Estimation

![Q Estimation](results/figures/replay_real_lite6/Fig_7_Q_estimation.png)

### 19.8 R Estimation

![R Estimation](results/figures/replay_real_lite6/Fig_8_R_estimation.png)

### 19.9 NIS Consistency

![NIS Consistency](results/figures/replay_real_lite6/Fig_9_NIS_consistency.png)

### 19.10 NEES Consistency

![NEES Consistency](results/figures/replay_real_lite6/Fig_10_NEES_consistency.png)

### 19.11 NIS/NEES Coverage

![NIS NEES Coverage](results/figures/replay_real_lite6/Fig_11_NIS_NEES_coverage.png)

---

## 20. Replay Validation Tables

The replay-based real Lite6 result tables are included in:

```text
results/tables/replay_real_lite6_timevarying_summary.csv
results/tables/replay_real_lite6_5_noise_cases_summary.csv
results/tables/replay_impulse_outlier_summary.csv
```

These tables summarize denoising performance, RMSE, covariance adaptation, and consistency behavior under realistic noise scenarios.

---

## 21. Animation

If an animation is exported, place it in:

```text
results/animations/
```

Recommended filename:

```text
results/animations/lite6_kalman_lstm_lqg_demo.gif
```

Then activate the following Markdown line:

```text
```

At the current repository state, the selected thesis figures are included, but no GIF file is included yet.

---

## 22. Evaluation Metrics

The project evaluates both estimation and control performance.

Main metrics include:

```text
Position RMSE
Velocity RMSE
NIS
NEES
Chi-square coverage
Denoising gain
Control input behavior
Tracking error
Q adaptation
R adaptation
```

### 22.1 RMSE

RMSE measures estimation error:

```text
RMSE = sqrt(mean(e_k^2))
```

where `e_k` is the estimation error.

### 22.2 NIS

NIS evaluates innovation consistency:

```text
NIS = nu^T S^{-1} nu
```

where:

```text
nu = innovation
S  = innovation covariance
```

### 22.3 NEES

NEES evaluates state-estimation consistency:

```text
NEES = e^T P^{-1} e
```

where:

```text
e = state-estimation error
P = state-estimation covariance
```

### 22.4 Denoising Gain

Denoising gain measures how much the estimator improves the noisy signal relative to the reference or clean signal.

### 22.5 Control Input

The control input is used to evaluate whether the estimator produces stable and reasonable feedback behavior inside the LQG loop.

---

## 23. Scripts

The repository contains selected scripts from the thesis workflow.

Main offline scripts:

```text
scripts/run_kf_baseline.py
scripts/run_sage_husa_baseline.py
scripts/run_20level_offline_pipeline.py
scripts/train_lstm_qr.py
scripts/train_20level_lstm_save.py
```

Main online ROS 2 scripts:

```text
scripts/online_lqg_joint2.py
scripts/online_lstm_kf_joint2.py
scripts/record_joint_states.py
scripts/move_joint2_traj.py
scripts/move_joint2_slow_wide.py
```

Main replay and real-data scripts:

```text
scripts/final_calibrated_timevarying_thesis.py
scripts/final_consistency_calibration_timevarying.py
scripts/final_timevarying_Q_NEES_thesis.py
scripts/replay_lite6_5_noise_cases.py
scripts/make_thesis_selected_noise_results.py
scripts/tune_timevarying_lstm_thesis.py
```

---

## 24. How to Run

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run offline validation:

```bash
python scripts/run_20level_offline_pipeline.py
```

Train the LSTM covariance model:

```bash
python scripts/train_lstm_qr.py
```

Run online ROS 2 LQG experiment:

```bash
python scripts/online_lqg_joint2.py
```

Run online LSTM-KF experiment:

```bash
python scripts/online_lstm_kf_joint2.py
```

Run replay-based Lite6 validation:

```bash
python scripts/replay_lite6_5_noise_cases.py
```

---

## 25. ROS 2 and Lite6 Notes

Some scripts are designed for ROS 2 Humble and the UFactory Lite6 robot setup.

The online ROS 2 scripts may require:

```text
Ubuntu 22.04
ROS 2 Humble
xArm/Lite6 ROS 2 packages
Lite6 controller configuration
joint_states topic
Lite6 trajectory controller
```

Some scripts may require adapting local paths depending on the machine and ROS 2 workspace.

---

## 26. Important Notes

This repository is organized for research review and thesis support.

It includes:

```text
selected code
selected figures
selected result tables
trained LSTM model
small sample data
documentation
```

It intentionally excludes:

```text
virtual environments
ROS 2 build folders
ROS 2 install folders
large raw datasets
temporary logs
cache folders
experimental scratch files
```

This keeps the repository clean, lightweight, and suitable for GitHub review.

---

## 27. Limitations

The current work has several limitations:

* The main model is a reduced joint-level model.
* Most validation focuses on Joint 2 of the Lite6 manipulator.
* The LSTM model is trained offline.
* Real-time deployment depends on ROS 2 timing and local hardware.
* Replay validation is not identical to a fully online hardware experiment.
* The covariance predictor may require retraining for other robots, joints, or motion profiles.
* Adaptive covariance estimates require careful scaling and bounds.
* The LSTM supports the estimator but does not provide a formal stability guarantee.
* The closed-loop LQG results depend on the selected state-space model and controller tuning.

---

## 28. Future Work

Future extensions include:

* Multi-joint extension
* Full manipulator state estimation
* Online adaptation of LSTM covariance prediction
* Formal stability analysis
* Embedded real-time implementation
* Hardware-in-the-loop validation
* Comparison with EKF, UKF, robust filters, and neural Kalman variants
* Integration with full trajectory control
* Deployment on real Lite6 closed-loop experiments
* Extension to multi-DOF robotic manipulators

---

## 29. Scientific Summary

The project shows that adaptive covariance prediction can be integrated with classical Kalman filtering and LQG control.

The key scientific idea is:

```text
Learning is used to adapt uncertainty.
Kalman filtering is used to estimate the state.
LQG is used to control the joint.
```

This provides a hybrid model-based and data-driven framework for robust robotic state estimation under time-varying measurement noise.

---

## 30. Author

Suleiman Diabat

