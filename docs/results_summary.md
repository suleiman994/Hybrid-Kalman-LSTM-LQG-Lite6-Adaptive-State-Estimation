# Results Summary

The repository includes three main result groups:

1. Offline validation:
   - compares static KF, Sage-Husa AKF, and LSTM-AKF under multiple noise levels.

2. Online ROS 2 closed-loop validation:
   - evaluates the estimators inside LQG control.

3. Replay-based real Lite6 validation:
   - uses recorded Lite6 joint data with time-varying noise and evaluates denoising, RMSE, Q/R adaptation, NIS, and NEES.

The key observation is that adaptive covariance prediction improves robustness when measurement noise is time-varying, but tuning, scaling, and consistency calibration remain important.
