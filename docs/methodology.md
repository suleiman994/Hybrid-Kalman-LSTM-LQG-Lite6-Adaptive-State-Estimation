# Methodology

The project combines model-based estimation and control with learning-based covariance prediction.

The main pipeline is:

1. Generate or record Lite6 joint motion data.
2. Add or observe time-varying measurement noise.
3. Train an LSTM model to predict adaptive covariance values.
4. Use the predicted Q and R inside a Kalman Filter.
5. Use the estimated state in an LQG controller.
6. Evaluate estimation accuracy, consistency, and closed-loop control behavior.

The LSTM does not replace the Kalman Filter. It supports the filter by adapting covariance estimates under changing noise conditions.
