import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

base = "/home/suleiman/joint2_clean_project"
indir = f"{base}/results/online_lqg_ros"
outdir = f"{base}/models"
os.makedirs(outdir, exist_ok=True)

files = [
    f"{indir}/online_lqg_static_rate40.csv",
    f"{indir}/online_lqg_sage_b002_k03_rate40.csv",
    f"{indir}/online_lqg_lstm_r025_k03_rate40.csv",
]

dfs = []
for f in files:
    if os.path.exists(f):
        df = pd.read_csv(f).dropna()
        df["source_file"] = os.path.basename(f)
        dfs.append(df)
        print("Loaded:", f, "rows=", len(df))
    else:
        print("Missing:", f)

if len(dfs) == 0:
    raise RuntimeError("No online LQG files found.")

allX = []
allY = []

for df in dfs:
    t = df["t"].to_numpy()
    dt = np.diff(t, prepend=t[0])
    dt[0] = np.median(np.diff(t))

    z = df["q_meas"].to_numpy()
    q_ref = df["q_ref"].to_numpy()
    qdot_ref = df["qdot_ref"].to_numpy()
    q_hat = df["q_hat"].to_numpy()
    qdot_hat = df["qdot_hat"].to_numpy()
    u = df["u"].to_numpy()

    innovation = df["innovation"].to_numpy()
    delta_innovation = np.diff(innovation, prepend=innovation[0])

    nis = df["NIS"].to_numpy()
    nees = df["NEES"].to_numpy()

    # previous NIS is online-available; current NEES is NOT used as input
    nis_prev = np.roll(nis, 1)
    nis_prev[0] = 1.0

    # online-safe tracking proxy: estimated tracking error, not true tracking error
    e_hat_ref = q_hat - q_ref
    abs_e_hat_ref = np.abs(e_hat_ref)

    Q_hat = np.maximum(df["Q_hat"].to_numpy(), 1e-10)
    R_hat = np.maximum(df["R_hat"].to_numpy(), 1e-10)

    # supervised targets may use true-based metrics because this is offline training
    R_target = R_hat * np.clip(nis, 0.25, 4.0)
    Q_target = Q_hat * np.clip(nees / 2.0, 0.25, 4.0)

    e_norm = abs_e_hat_ref / (np.percentile(abs_e_hat_ref, 90) + 1e-9)
    u_norm = np.abs(u) / (np.percentile(np.abs(u), 90) + 1e-9)

    # closed-loop-aware shaping
    R_target = R_target * np.clip(1.0 - 0.10 * e_norm + 0.05 * u_norm, 0.6, 1.4)
    Q_target = Q_target * np.clip(1.0 + 0.10 * e_norm, 0.8, 1.5)

    Q_target = np.clip(Q_target, 1e-10, 1e-3)
    R_target = np.clip(R_target, 1e-10, 1e-2)

    X = np.column_stack([
        dt,
        z,
        q_ref,
        qdot_ref,
        q_hat,
        qdot_hat,
        innovation,
        delta_innovation,
        u,
        e_hat_ref,
        abs_e_hat_ref,
        nis_prev
    ]).astype(np.float32)

    Y = np.column_stack([
        np.log(Q_target),
        np.log(R_target)
    ]).astype(np.float32)

    allX.append(X)
    allY.append(Y)

X = np.vstack(allX)
Y = np.vstack(allY)

x_mean = X.mean(axis=0)
x_std = X.std(axis=0) + 1e-8
Xn = (X - x_mean) / x_std

win = 64
idx = np.arange(win, len(Xn))

rng = np.random.default_rng(55)
rng.shuffle(idx)

split = int(0.8 * len(idx))
train_idx = idx[:split]
val_idx = idx[split:]

class SeqDS(Dataset):
    def __init__(self, idx):
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]
        xb = Xn[k-win:k]
        yb = Y[k]
        return torch.tensor(xb, dtype=torch.float32), torch.tensor(yb, dtype=torch.float32)

train_loader = DataLoader(SeqDS(train_idx), batch_size=128, shuffle=True)
val_loader = DataLoader(SeqDS(val_idx), batch_size=128, shuffle=False)

class ControllerAwareLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(12, 64, 2, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.fc(y[:, -1, :])

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ControllerAwareLSTM().to(device)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.MSELoss()

best_val = 1e99
best_state = None

for ep in range(1, 81):
    model.train()
    tr = 0.0

    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)

        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()

        tr += loss.item() * xb.shape[0]

    tr /= len(train_idx)

    model.eval()
    va = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            loss = loss_fn(model(xb), yb)
            va += loss.item() * xb.shape[0]

    va /= len(val_idx)

    if va < best_val:
        best_val = va
        best_state = model.state_dict()

    if ep % 10 == 0:
        print(f"epoch={ep:03d} train={tr:.6f} val={va:.6f}")

model.load_state_dict(best_state)

save_path = f"{outdir}/controller_aware_lstm_qr_safe.pt"

torch.save({
    "model_state": model.state_dict(),
    "x_mean": x_mean,
    "x_std": x_std,
    "win": win,
    "input_cols": [
        "dt",
        "z",
        "q_ref",
        "qdot_ref",
        "q_hat",
        "qdot_hat",
        "innovation",
        "delta_innovation",
        "u",
        "estimated_tracking_error",
        "abs_estimated_tracking_error",
        "previous_NIS"
    ],
    "target_cols": ["Q_target", "R_target"],
    "description": "Online-safe controller-aware LSTM covariance predictor. NEES is used only for training targets, not as online input."
}, save_path)

print("Best val:", best_val)
print("Saved:", save_path)
