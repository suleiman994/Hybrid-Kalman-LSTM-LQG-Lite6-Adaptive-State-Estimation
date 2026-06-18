import os, csv, time
import numpy as np
import torch
import torch.nn as nn
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from scipy.linalg import solve_discrete_are

OLD_LSTM_MODEL = "/home/suleiman/joint2_clean_project/models/lstm_qr_20level.pt"
CA_LSTM_MODEL  = "/home/suleiman/joint2_clean_project/models/controller_aware_lstm_qr_safe.pt"

OUT_DIR = "/home/suleiman/joint2_clean_project/results/online_lqg_ros"
os.makedirs(OUT_DIR, exist_ok=True)

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

sigma_R_levels = np.array([
    0.0010, 0.0017, 0.0027, 0.0037, 0.0049,
    0.0066, 0.0061, 0.0080, 0.0093, 0.0081,
    0.0115, 0.0104, 0.0108, 0.0164, 0.0176,
    0.0179, 0.0152, 0.0157, 0.0204, 0.0195
])

class OldLSTMQR(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(7, 64, 2, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.fc(y[:, -1, :])

class ControllerAwareLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(12, 64, 2, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.fc(y[:, -1, :])

class OnlineLQGJoint2(Node):
    def __init__(self):
        super().__init__("online_lqg_joint2")

        self.declare_parameter("mode", "static")  # static, sage, lstm, ca_lstm
        self.declare_parameter("duration", 70.0)
        self.declare_parameter("rate", 40.0)
        self.declare_parameter("amp", 0.25)
        self.declare_parameter("period", 40.0)
        self.declare_parameter("seed", 11)
        self.declare_parameter("ref_type", "sine")      # sine, multi_sine
        self.declare_parameter("noise_type", "base")    # base, abrupt_high
        self.declare_parameter("q_scale", 1.0)
        self.declare_parameter("r_scale", 1.0)
        self.declare_parameter("k_scale", 1.0)
        self.declare_parameter("sage_b", 0.02)

        self.mode = self.get_parameter("mode").value
        self.duration = float(self.get_parameter("duration").value)
        self.rate = float(self.get_parameter("rate").value)
        self.amp = float(self.get_parameter("amp").value)
        self.period = float(self.get_parameter("period").value)
        self.seed = int(self.get_parameter("seed").value)
        self.ref_type = str(self.get_parameter("ref_type").value)
        self.noise_type = str(self.get_parameter("noise_type").value)
        self.q_scale = float(self.get_parameter("q_scale").value)
        self.r_scale = float(self.get_parameter("r_scale").value)
        self.k_scale = float(self.get_parameter("k_scale").value)
        self.sage_b = float(self.get_parameter("sage_b").value)

        assert self.mode in ["static", "sage", "lstm", "ca_lstm"]

        self.rng = np.random.default_rng(self.seed)

        self.latest_msg = None
        self.t0 = None
        self.last_time = None
        self.q_start = None
        self.prev_q_true = None
        self.prev_innov = 0.0
        self.prev_NIS = 1.0
        self.last_u = 0.0

        self.H = np.array([[1.0, 0.0]])
        self.x_est = None
        self.P = np.diag([0.01, 1.0])
        self.x_cmd = None

        self.Q_static = 1e-6
        self.R_static = float(np.median(sigma_R_levels**2))
        self.R_sage = self.R_static

        self.feature_buffer = []
        self.model = None
        self.x_mean = None
        self.x_std = None
        self.win = 64

        if self.mode == "lstm":
            ckpt = torch.load(OLD_LSTM_MODEL, map_location="cpu", weights_only=False)
            self.model = OldLSTMQR()
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.x_mean = ckpt["x_mean"]
            self.x_std = ckpt["x_std"]
            self.win = int(ckpt["win"])

        if self.mode == "ca_lstm":
            ckpt = torch.load(CA_LSTM_MODEL, map_location="cpu", weights_only=False)
            self.model = ControllerAwareLSTM()
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            self.x_mean = ckpt["x_mean"]
            self.x_std = ckpt["x_std"]
            self.win = int(ckpt["win"])

        dt_nom = 1.0 / self.rate
        A_nom = np.array([[1.0, dt_nom], [0.0, 1.0]])
        B_nom = np.array([[0.5 * dt_nom**2], [dt_nom]])

        Q_lqr = np.diag([100.0, 1.0])
        R_lqr = np.array([[0.01]])
        P_lqr = solve_discrete_are(A_nom, B_nom, Q_lqr, R_lqr)
        self.K_lqr = np.linalg.inv(B_nom.T @ P_lqr @ B_nom + R_lqr) @ (B_nom.T @ P_lqr @ A_nom)

        self.u_max = 2.0

        self.sub = self.create_subscription(JointState, "/joint_states", self.joint_cb, 10)
        self.pub = self.create_publisher(JointTrajectory, "/lite6_traj_controller/joint_trajectory", 10)

        self.csv_path = os.path.join(OUT_DIR, f"online_lqg_{self.mode}.csv")
        self.f = open(self.csv_path, "w", newline="")
        self.w = csv.writer(self.f)

        self.w.writerow([
            "t", "mode",
            "q_ref", "qdot_ref", "qddot_ref",
            "q_true", "qdot_true",
            "q_meas",
            "q_hat", "qdot_hat",
            "q_cmd", "u",
            "R_true", "R_hat", "Q_hat",
            "innovation", "NIS", "NEES",
            "tracking_error", "estimation_error_q"
        ])

        self.timer = self.create_timer(1.0 / self.rate, self.step)

        self.get_logger().info("ONLINE CLOSED-LOOP LQG STARTED")
        self.get_logger().info(f"mode = {self.mode}")
        self.get_logger().info(f"rate = {self.rate}")
        self.get_logger().info(f"k_scale = {self.k_scale}")
        self.get_logger().info(f"output = {self.csv_path}")

    def joint_cb(self, msg):
        self.latest_msg = msg

    def get_joint_positions(self, msg):
        return {name: float(value) for name, value in zip(msg.name, msg.position)}

    def get_joint2_state(self, msg, dt):
        j = msg.name.index("joint2")
        q = float(msg.position[j])

        if len(msg.velocity) == len(msg.name):
            qdot = float(msg.velocity[j])
        else:
            if self.prev_q_true is None:
                qdot = 0.0
            else:
                qdot = (q - self.prev_q_true) / max(dt, 1e-6)

        self.prev_q_true = q
        return q, qdot

    def reference(self, t):
        w = 2.0 * np.pi / self.period

        if self.ref_type == "multi_sine":
            # Unseen generalization trajectory: two-frequency smooth reference
            q_ref = self.q_start + self.amp * (
                0.70 * np.sin(w * t) +
                0.30 * np.sin(2.3 * w * t + 0.4)
            )
            qdot_ref = self.amp * (
                0.70 * w * np.cos(w * t) +
                0.30 * 2.3 * w * np.cos(2.3 * w * t + 0.4)
            )
            qddot_ref = self.amp * (
                -0.70 * w * w * np.sin(w * t) -
                0.30 * (2.3 * w) ** 2 * np.sin(2.3 * w * t + 0.4)
            )
        else:
            # Baseline reference used in the main online experiment
            q_ref = self.q_start + self.amp * np.sin(w * t)
            qdot_ref = self.amp * w * np.cos(w * t)
            qddot_ref = -self.amp * w * w * np.sin(w * t)

        return q_ref, qdot_ref, qddot_ref

    def noise_variance(self, t):
        # Baseline twenty-level time-varying measurement-noise profile
        T = max(self.duration, 1e-9)
        idx = int(np.clip(np.floor((t / T) * len(sigma_R_levels)), 0, len(sigma_R_levels) - 1))
        sigma = float(sigma_R_levels[idx])

        if self.noise_type == "abrupt_high":
            # Unseen generalization noise: abrupt high-noise intervals
            if 18.0 <= t < 28.0:
                sigma *= 2.2
            elif 45.0 <= t < 55.0:
                sigma *= 2.8
            elif 62.0 <= t < 68.0:
                sigma *= 2.0

        return sigma ** 2

    def publish_command(self, q_cmd):
        pos_now = self.get_joint_positions(self.latest_msg)
        if not all(j in pos_now for j in ARM_JOINTS):
            return

        positions = [pos_now[j] for j in ARM_JOINTS]
        positions[ARM_JOINTS.index("joint2")] = float(q_cmd)

        traj = JointTrajectory()
        traj.header.stamp = self.get_clock().now().to_msg()
        traj.joint_names = ARM_JOINTS

        pt = JointTrajectoryPoint()
        pt.positions = positions
        pt.velocities = [0.0] * len(ARM_JOINTS)
        pt.time_from_start = Duration(sec=0, nanosec=int(0.08 * 1e9))

        traj.points.append(pt)
        self.pub.publish(traj)

    def predict_covariances(self, dt, z, q_ref, qdot_ref, x_pred, innovation, delta_innov, u_prev, nis_prev):
        if self.mode == "static":
            return self.Q_static, self.R_static

        if self.mode == "sage":
            HPHT = float((self.H @ self.P @ self.H.T)[0, 0])
            R_new = innovation**2 - HPHT
            self.R_sage = (1.0 - self.sage_b) * self.R_sage + self.sage_b * R_new
            self.R_sage = float(np.clip(self.R_sage, 1e-8, 1e-2))
            return self.Q_static, self.R_sage

        if self.mode == "lstm":
            feat = np.array([
                dt,
                z,
                x_pred[0, 0],
                x_pred[1, 0],
                innovation,
                delta_innov,
                u_prev
            ], dtype=np.float32)

        elif self.mode == "ca_lstm":
            e_hat_ref = float(x_pred[0, 0] - q_ref)
            feat = np.array([
                dt,
                z,
                q_ref,
                qdot_ref,
                x_pred[0, 0],
                x_pred[1, 0],
                innovation,
                delta_innov,
                u_prev,
                e_hat_ref,
                abs(e_hat_ref),
                nis_prev
            ], dtype=np.float32)

        self.feature_buffer.append(feat)

        if len(self.feature_buffer) < self.win:
            return self.Q_static, self.R_static

        X = np.array(self.feature_buffer[-self.win:], dtype=np.float32)
        Xn = (X - self.x_mean) / self.x_std

        with torch.no_grad():
            xb = torch.tensor(Xn, dtype=torch.float32).unsqueeze(0)
            pred_log = self.model(xb).numpy().flatten()
            pred = np.exp(pred_log)

        Q_hat = float(np.clip(pred[0], 1e-10, 1e-3))
        R_hat = float(np.clip(pred[1], 1e-10, 1e-2))

        Q_hat = float(np.clip(Q_hat * self.q_scale, 1e-10, 1e-2))
        R_hat = float(np.clip(R_hat * self.r_scale, 1e-10, 1e-1))

        return Q_hat, R_hat

    def step(self):
        if self.latest_msg is None:
            return

        now = time.time()

        if self.t0 is None:
            self.t0 = now
            self.last_time = now

            pos_now = self.get_joint_positions(self.latest_msg)
            if "joint2" not in pos_now:
                return

            self.q_start = pos_now["joint2"]
            self.x_est = np.array([[self.q_start], [0.0]])
            self.x_cmd = np.array([[self.q_start], [0.0]])
            self.get_logger().info(f"Initial joint2 = {self.q_start:.5f} rad")

        t = now - self.t0
        dt = max(now - self.last_time, 1e-6)
        self.last_time = now

        if t >= self.duration:
            self.f.close()
            self.get_logger().info("ONLINE CLOSED-LOOP LQG FINISHED")
            self.get_logger().info(f"Saved CSV: {self.csv_path}")
            rclpy.shutdown()
            return

        q_true, qdot_true = self.get_joint2_state(self.latest_msg, dt)
        q_ref, qdot_ref, qddot_ref = self.reference(t)

        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([[0.5 * dt**2], [dt]])

        R_true = self.noise_variance(t)
        z = q_true + self.rng.normal(0.0, np.sqrt(R_true))

        x_pred = A @ self.x_est + B * self.last_u
        innovation = float(z - (self.H @ x_pred)[0, 0])
        delta_innov = innovation - self.prev_innov
        self.prev_innov = innovation

        Q_hat, R_hat = self.predict_covariances(
            dt, z, q_ref, qdot_ref, x_pred,
            innovation, delta_innov, self.last_u, self.prev_NIS
        )

        Q = Q_hat * np.eye(2)
        R = np.array([[R_hat]])

        P_pred = A @ self.P @ A.T + Q
        y = np.array([[innovation]])
        S = self.H @ P_pred @ self.H.T + R
        Kf = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x_est = x_pred + Kf @ y
        I = np.eye(2)
        self.P = (I - Kf @ self.H) @ P_pred @ (I - Kf @ self.H).T + Kf @ R @ Kf.T

        NIS = float((y.T @ np.linalg.inv(S) @ y).item())
        self.prev_NIS = NIS

        x_ref = np.array([[q_ref], [qdot_ref]])
        u_fb = float((-self.K_lqr @ (self.x_est - x_ref)).item())
        u = float(np.clip(qddot_ref + self.k_scale * u_fb, -self.u_max, self.u_max))
        self.last_u = u

        self.x_cmd = A @ self.x_cmd + B * u
        q_cmd = float(self.x_cmd[0, 0])
        self.publish_command(q_cmd)

        e = np.array([[q_true], [qdot_true]]) - self.x_est
        NEES = float((e.T @ np.linalg.inv(self.P) @ e).item())

        tracking_error = q_true - q_ref
        estimation_error_q = self.x_est[0, 0] - q_true

        self.w.writerow([
            t, self.mode,
            q_ref, qdot_ref, qddot_ref,
            q_true, qdot_true,
            z,
            self.x_est[0, 0], self.x_est[1, 0],
            q_cmd, u,
            R_true, R_hat, Q_hat,
            innovation, NIS, NEES,
            tracking_error, estimation_error_q
        ])

def main(args=None):
    rclpy.init(args=args)
    node = OnlineLQGJoint2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    try:
        node.f.close()
    except Exception:
        pass

    if rclpy.ok():
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
