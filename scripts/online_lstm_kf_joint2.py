import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import numpy as np
import torch
import torch.nn as nn
import csv, os, time

MODEL_PATH = "/home/suleiman/joint2_clean_project/models/lstm_qr_20level.pt"
OUT_CSV = "/home/suleiman/joint2_clean_project/online_joint2_lstm_kf.csv"

sigma_R_levels = np.array([
    0.0010,0.0017,0.0027,0.0037,0.0049,
    0.0066,0.0061,0.0080,0.0093,0.0081,
    0.0115,0.0104,0.0108,0.0164,0.0176,
    0.0179,0.0157,0.0152,0.0204,0.0195
])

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

class OnlineLSTMKF(Node):
    def __init__(self):
        super().__init__("online_lstm_kf_joint2")

        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        self.model = LSTMQR()
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.x_mean = ckpt["x_mean"]
        self.x_std = ckpt["x_std"]
        self.win = int(ckpt["win"])

        self.H = np.array([[1.0, 0.0]])

        self.x = None
        self.P = np.diag([0.01, 1.0])

        self.t0 = None
        self.last_t = None
        self.prev_innov = 0.0
        self.prev_z = None
        self.prev_zdot = 0.0

        self.feature_buffer = []

        self.rng = np.random.default_rng(42)

        os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
        self.f = open(OUT_CSV, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow([
            "t","q2_true","q2_meas","q2_hat","q2dot_hat",
            "sigma_R","R_true","R_hat","Q_hat",
            "innovation","delta_innovation"
        ])

        self.sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.cb,
            10
        )

        self.get_logger().info("Online LSTM-adaptive KF started.")
        self.get_logger().info(f"Saving CSV to: {OUT_CSV}")

    def get_sigma(self, t):
        idx = int((t / 60.0) * 20)
        idx = max(0, min(19, idx))
        return float(sigma_R_levels[idx])

    def cb(self, msg):
        if "joint2" not in msg.name:
            return

        now = time.time()
        if self.t0 is None:
            self.t0 = now
            self.last_t = now

        t = now - self.t0
        dt = max(now - self.last_t, 1e-6)
        self.last_t = now

        j = msg.name.index("joint2")
        q_true = float(msg.position[j])

        sigma_R = self.get_sigma(t)
        R_true = sigma_R ** 2

        noise = self.rng.normal(0.0, sigma_R)
        z = q_true + noise

        if self.x is None:
            self.x = np.array([[z], [0.0]])

        A = np.array([[1.0, dt],
                      [0.0, 1.0]])

        x_pred = A @ self.x

        if self.prev_z is None:
            zdot = 0.0
            u_proxy = 0.0
        else:
            zdot = (z - self.prev_z) / dt
            u_proxy = (zdot - self.prev_zdot) / dt

        self.prev_z = z
        self.prev_zdot = zdot

        innov = float(z - (self.H @ x_pred)[0, 0])
        dinnov = innov - self.prev_innov
        self.prev_innov = innov

        feat = np.array([
            dt,
            z,
            x_pred[0,0],
            x_pred[1,0],
            innov,
            dinnov,
            u_proxy
        ], dtype=np.float32)

        self.feature_buffer.append(feat)

        Q_hat = 1e-6
        R_hat = R_true

        if len(self.feature_buffer) >= self.win:
            X = np.array(self.feature_buffer[-self.win:], dtype=np.float32)
            Xn = (X - self.x_mean) / self.x_std

            with torch.no_grad():
                xb = torch.tensor(Xn, dtype=torch.float32).unsqueeze(0)
                pred_log = self.model(xb).numpy().flatten()
                pred = np.exp(pred_log)

            Q_hat = float(np.clip(pred[0], 1e-8, 1e-3))
            R_hat = float(np.clip(pred[1], 1e-7, 1e-2))

        Q = Q_hat * np.eye(2)
        R = np.array([[R_hat]])

        P_pred = A @ self.P @ A.T + Q

        y = np.array([[innov]])
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x = x_pred + K @ y
        I = np.eye(2)
        self.P = (I - K @ self.H) @ P_pred @ (I - K @ self.H).T + K @ R @ K.T

        self.w.writerow([
            t, q_true, z, self.x[0,0], self.x[1,0],
            sigma_R, R_true, R_hat, Q_hat,
            innov, dinnov
        ])

        if int(t) % 5 == 0 and abs((t % 5)) < 0.02:
            self.get_logger().info(
                f"t={t:.2f}s q_true={q_true:.4f} z={z:.4f} "
                f"q_hat={self.x[0,0]:.4f} R_hat={R_hat:.8f}"
            )

    def destroy_node(self):
        try:
            self.f.close()
        except Exception:
            pass
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = OnlineLSTMKF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
