import numpy as np, pandas as pd, os, json
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import chi2

base = "/home/suleiman/joint2_clean_project"
inp = f"{base}/data/joint2_slow_clean.csv"
outdir = f"{base}/results/offline_20levels"
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(inp)
t = df["t"].to_numpy()
q_true = df["q2_true"].to_numpy()
qdot_true = df["q2dot_true"].to_numpy()
u = df["u"].to_numpy()
N = len(df)

# 20 levels مثل الشكل
sigma_R_levels = np.array([
    0.0010,0.0017,0.0027,0.0037,0.0049,
    0.0066,0.0061,0.0080,0.0093,0.0081,
    0.0115,0.0104,0.0108,0.0164,0.0176,
    0.0179,0.0157,0.0152,0.0204,0.0195
])

sigma_Q_levels = np.array([
    0.0005,0.0007,0.0010,0.0013,0.0014,
    0.0017,0.0018,0.0029,0.0030,0.0034,
    0.0027,0.0043,0.0045,0.0037,0.0040,
    0.0043,0.0048,0.0055,0.0056,0.0055
])

segment = np.floor(np.linspace(0, 20, N, endpoint=False)).astype(int)
segment = np.clip(segment, 0, 19)

sigma_R = sigma_R_levels[segment]
sigma_Q = sigma_Q_levels[segment]

np.random.seed(42)
noise = np.random.normal(0, sigma_R)
z = q_true + noise

R_true = sigma_R**2
Q_true = sigma_Q**2

data = pd.DataFrame({
    "t": t,
    "q_true": q_true,
    "qdot_true": qdot_true,
    "z": z,
    "u": u,
    "sigma_Q": sigma_Q,
    "sigma_R": sigma_R,
    "Q_true": Q_true,
    "R_true": R_true,
    "level": segment + 1
})
data.to_csv(f"{outdir}/joint2_20level_dataset.csv", index=False)

plt.figure(figsize=(8,4))
plt.step(t, sigma_Q, label=r"$\sigma_Q$")
plt.step(t, sigma_R, label=r"$\sigma_R$")
plt.xlabel("Time [s]")
plt.ylabel("Noise std")
plt.title("Time-varying process/measurement noise (20 levels)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/noise_20levels.png", dpi=200)

H = np.array([[1.0, 0.0]])

def run_kf(Q_seq, R_seq, name):
    x = np.array([[z[0]], [0.0]])
    P = np.diag([0.01, 1.0])
    qhat, qdothat, nis, nees = [], [], [], []

    for k in range(N):
        dt = np.median(np.diff(t)) if k == 0 else max(t[k]-t[k-1], 1e-6)
        A = np.array([[1.0, dt], [0.0, 1.0]])
        Q = Q_seq[k] * np.eye(2)
        R = np.array([[R_seq[k]]])

        x_pred = A @ x
        P_pred = A @ P @ A.T + Q

        y = np.array([[z[k]]]) - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        x = x_pred + K @ y
        I = np.eye(2)
        P = (I - K @ H) @ P_pred @ (I - K @ H).T + K @ R @ K.T

        qhat.append(x[0,0])
        qdothat.append(x[1,0])
        nis.append((y.T @ np.linalg.inv(S) @ y).item())

        e = np.array([[q_true[k]], [qdot_true[k]]]) - x
        nees.append((e.T @ np.linalg.inv(P) @ e).item())

    qhat = np.array(qhat)
    qdothat = np.array(qdothat)
    nis = np.array(nis)
    nees = np.array(nees)

    nis_low, nis_high = chi2.ppf([0.025,0.975], df=1)
    nees_low, nees_high = chi2.ppf([0.025,0.975], df=2)

    return {
        "name": name,
        "qhat": qhat,
        "qdothat": qdothat,
        "nis": nis,
        "nees": nees,
        "metrics": {
            "method": name,
            "rmse_q": float(np.sqrt(np.mean((qhat-q_true)**2))),
            "rmse_qdot": float(np.sqrt(np.mean((qdothat-qdot_true)**2))),
            "mean_NIS": float(np.mean(nis)),
            "mean_NEES": float(np.mean(nees)),
            "NIS_95_coverage_percent": float(np.mean((nis>=nis_low)&(nis<=nis_high))*100),
            "NEES_95_coverage_percent": float(np.mean((nees>=nees_low)&(nees<=nees_high))*100)
        }
    }

Q_nom = np.ones(N) * np.median(Q_true)
R_nom = np.ones(N) * np.median(R_true)

kf = run_kf(Q_nom, R_nom, "Static KF")

# make LSTM features from nominal KF prediction
x = np.array([[z[0]], [0.0]])
P = np.diag([0.01, 1.0])
features = []
prev_innov = 0.0

for k in range(N):
    dt = np.median(np.diff(t)) if k == 0 else max(t[k]-t[k-1], 1e-6)
    A = np.array([[1.0, dt], [0.0, 1.0]])
    Q = Q_nom[k] * np.eye(2)
    R = np.array([[R_nom[k]]])

    x_pred = A @ x
    P_pred = A @ P @ A.T + Q

    innov = float(z[k] - (H @ x_pred)[0,0])
    dinnov = innov - prev_innov
    prev_innov = innov

    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)
    x = x_pred + K @ np.array([[innov]])
    I = np.eye(2)
    P = (I-K@H)@P_pred@(I-K@H).T + K@R@K.T

    features.append([dt, z[k], x_pred[0,0], x_pred[1,0], innov, dinnov, u[k]])

X = np.array(features, dtype=np.float32)
Y = np.stack([Q_true, R_true], axis=1).astype(np.float32)
Ylog = np.log(Y + 1e-12)

xm, xs = X.mean(0), X.std(0)+1e-8
Xn = (X-xm)/xs
win = 64

class SeqDS(Dataset):
    def __init__(self, idx):
        self.idx = idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        k = self.idx[i]
        return torch.tensor(Xn[k-win:k]), torch.tensor(Ylog[k])

idx = np.arange(win, N)
rng = np.random.default_rng(1)
rng.shuffle(idx)
split = int(0.8*len(idx))
train_idx, val_idx = idx[:split], idx[split:]

train_loader = DataLoader(SeqDS(train_idx), batch_size=128, shuffle=True)
val_loader = DataLoader(SeqDS(val_idx), batch_size=128)

class LSTMQR(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(7,64,2,batch_first=True,dropout=0.1)
        self.fc = nn.Sequential(nn.Linear(64,64), nn.ReLU(), nn.Linear(64,2))
    def forward(self,x):
        y,_ = self.lstm(x)
        return self.fc(y[:,-1,:])

device = "cuda" if torch.cuda.is_available() else "cpu"
model = LSTMQR().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.MSELoss()
hist=[]

for ep in range(1,81):
    model.train(); tr=0
    for xb,yb in train_loader:
        xb,yb=xb.to(device),yb.to(device)
        opt.zero_grad()
        loss=loss_fn(model(xb),yb)
        loss.backward(); opt.step()
        tr += loss.item()*len(xb)
    tr/=len(train_idx)

    model.eval(); va=0
    with torch.no_grad():
        for xb,yb in val_loader:
            xb,yb=xb.to(device),yb.to(device)
            va += loss_fn(model(xb),yb).item()*len(xb)
    va/=len(val_idx)
    hist.append([ep,tr,va])
    if ep%10==0:
        print(f"epoch={ep:03d} train={tr:.6f} val={va:.6f}")

hist=pd.DataFrame(hist,columns=["epoch","train_loss","val_loss"])
hist.to_csv(f"{outdir}/loss_history.csv",index=False)

plt.figure(figsize=(8,4))
plt.plot(hist.epoch,hist.train_loss,label="train")
plt.plot(hist.epoch,hist.val_loss,label="validation")
plt.xlabel("Epoch"); plt.ylabel("MSE loss")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(f"{outdir}/training_validation_loss.png",dpi=200)

Q_hat=np.ones(N)*np.median(Q_true)
R_hat=np.ones(N)*np.median(R_true)

model.eval()
with torch.no_grad():
    for k in range(win,N):
        xb=torch.tensor(Xn[k-win:k],dtype=torch.float32).unsqueeze(0).to(device)
        pred=np.exp(model(xb).cpu().numpy().flatten())
        Q_hat[k]=np.clip(pred[0],1e-8,1e-3)
        R_hat[k]=np.clip(pred[1],1e-7,1e-2)

lstm = run_kf(Q_hat, R_hat, "LSTM-adaptive KF")

summary = pd.DataFrame([kf["metrics"], lstm["metrics"]])
summary.to_csv(f"{outdir}/comparison_table.csv",index=False)

res = data.copy()
res["qhat_static_kf"] = kf["qhat"]
res["qhat_lstm_kf"] = lstm["qhat"]
res["Q_hat"] = Q_hat
res["R_hat"] = R_hat
res["nis_static_kf"] = kf["nis"]
res["nees_static_kf"] = kf["nees"]
res["nis_lstm_kf"] = lstm["nis"]
res["nees_lstm_kf"] = lstm["nees"]
res.to_csv(f"{outdir}/all_results.csv",index=False)

plt.figure(figsize=(10,5))
plt.plot(t,q_true,label="q_true")
plt.plot(t,z,label="q_meas",alpha=0.35)
plt.plot(t,kf["qhat"],label="Static KF")
plt.plot(t,lstm["qhat"],label="LSTM-adaptive KF")
plt.xlabel("Time [s]"); plt.ylabel("Joint 2 position [rad]")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(f"{outdir}/position_comparison.png",dpi=200)

plt.figure(figsize=(10,4))
plt.step(t,Q_true,label="Q_true")
plt.plot(t,Q_hat,label="Q_hat")
plt.xlabel("Time [s]"); plt.ylabel("Q")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(f"{outdir}/Q_true_vs_Q_hat.png",dpi=200)

plt.figure(figsize=(10,4))
plt.step(t,R_true,label="R_true")
plt.plot(t,R_hat,label="R_hat")
plt.xlabel("Time [s]"); plt.ylabel("R")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(f"{outdir}/R_true_vs_R_hat.png",dpi=200)

nis_low,nis_high=chi2.ppf([0.025,0.975],df=1)
nees_low,nees_high=chi2.ppf([0.025,0.975],df=2)

plt.figure(figsize=(10,4))
plt.plot(t,lstm["nis"],label="NIS")
plt.axhline(nis_low,linestyle="--",label="95% lower")
plt.axhline(nis_high,linestyle="--",label="95% upper")
plt.xlabel("Time [s]"); plt.ylabel("NIS, df=1")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(f"{outdir}/NIS_chi_square_bounds.png",dpi=200)

plt.figure(figsize=(10,4))
plt.plot(t,lstm["nees"],label="NEES")
plt.axhline(nees_low,linestyle="--",label="95% lower")
plt.axhline(nees_high,linestyle="--",label="95% upper")
plt.xlabel("Time [s]"); plt.ylabel("NEES, df=2")
plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(f"{outdir}/NEES_chi_square_bounds.png",dpi=200)

print("\nSUMMARY")
print(summary.to_string(index=False))
print("\nSaved to:", outdir)
