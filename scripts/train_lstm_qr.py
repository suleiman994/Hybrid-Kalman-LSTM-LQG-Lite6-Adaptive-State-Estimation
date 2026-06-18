import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os, json

data_file = "/home/suleiman/joint2_clean_project/data/joint2_lstm_features.csv"
outdir = "/home/suleiman/joint2_clean_project/results/lstm_qr"
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(data_file)

input_cols = ["dt", "z", "q_pred", "qdot_pred", "innovation", "delta_innovation", "u"]
target_cols = ["Q_true", "R_true"]

X = df[input_cols].to_numpy(dtype=np.float32)
Y = df[target_cols].to_numpy(dtype=np.float32)

# train targets in log scale
Y_log = np.log(Y + 1e-12)

# normalize inputs
x_mean = X.mean(axis=0)
x_std = X.std(axis=0) + 1e-8
Xn = (X - x_mean) / x_std

win = 64

class SeqDataset(Dataset):
    def __init__(self, X, Y, start, end, win):
        self.X = X
        self.Y = Y
        self.indices = list(range(start + win, end))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        k = self.indices[i]
        return (
            torch.tensor(self.X[k-win:k], dtype=torch.float32),
            torch.tensor(self.Y[k], dtype=torch.float32)
        )

N = len(df)
split = int(0.8 * N)

train_ds = SeqDataset(Xn, Y_log, 0, split, win)
val_ds   = SeqDataset(Xn, Y_log, split-win, N, win)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=128, shuffle=False)

class LSTMQR(nn.Module):
    def __init__(self, in_dim=7, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        y, _ = self.lstm(x)
        last = y[:, -1, :]
        return self.fc(last)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LSTMQR().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.MSELoss()

history = []

for epoch in range(1, 81):
    model.train()
    train_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        opt.step()
        train_loss += loss.item() * len(xb)

    train_loss /= len(train_ds)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            val_loss += loss.item() * len(xb)

    val_loss /= len(val_ds)
    history.append([epoch, train_loss, val_loss])

    if epoch % 10 == 0:
        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

torch.save({
    "model_state": model.state_dict(),
    "input_cols": input_cols,
    "target_cols": target_cols,
    "x_mean": x_mean,
    "x_std": x_std,
    "win": win
}, os.path.join(outdir, "lstm_qr.pt"))

hist = pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss"])
hist.to_csv(os.path.join(outdir, "loss_history.csv"), index=False)

plt.figure(figsize=(8,4))
plt.plot(hist["epoch"], hist["train_loss"], label="train")
plt.plot(hist["epoch"], hist["val_loss"], label="validation")
plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(outdir, "training_validation_loss.png"), dpi=200)

print("Saved model:", os.path.join(outdir, "lstm_qr.pt"))
print("Saved loss plot:", os.path.join(outdir, "training_validation_loss.png"))
