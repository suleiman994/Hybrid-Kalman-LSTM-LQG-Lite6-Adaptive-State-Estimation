import numpy as np, pandas as pd, os, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

base="/home/suleiman/joint2_clean_project"
data_file=f"{base}/results/offline_20levels/joint2_20level_dataset.csv"
outdir=f"{base}/models"
os.makedirs(outdir, exist_ok=True)

df=pd.read_csv(data_file)
t=df["t"].to_numpy()
z=df["z"].to_numpy()
q_true=df["q_true"].to_numpy()
u=df["u"].to_numpy()
Q_true=df["Q_true"].to_numpy()
R_true=df["R_true"].to_numpy()
N=len(df)

H=np.array([[1.0,0.0]])
Q_nom=np.ones(N)*np.median(Q_true)
R_nom=np.ones(N)*np.median(R_true)

x=np.array([[z[0]],[0.0]])
P=np.diag([0.01,1.0])
prev_innov=0.0
features=[]

for k in range(N):
    dt=np.median(np.diff(t)) if k==0 else max(t[k]-t[k-1],1e-6)
    A=np.array([[1.0,dt],[0.0,1.0]])
    Q=Q_nom[k]*np.eye(2)
    R=np.array([[R_nom[k]]])

    x_pred=A@x
    P_pred=A@P@A.T+Q

    innov=float(z[k]-(H@x_pred)[0,0])
    dinnov=innov-prev_innov
    prev_innov=innov

    S=H@P_pred@H.T+R
    K=P_pred@H.T@np.linalg.inv(S)
    x=x_pred+K@np.array([[innov]])
    I=np.eye(2)
    P=(I-K@H)@P_pred@(I-K@H).T+K@R@K.T

    features.append([dt,z[k],x_pred[0,0],x_pred[1,0],innov,dinnov,u[k]])

X=np.array(features,dtype=np.float32)
Y=np.stack([Q_true,R_true],axis=1).astype(np.float32)
Ylog=np.log(Y+1e-12)

xm=X.mean(0)
xs=X.std(0)+1e-8
Xn=(X-xm)/xs
win=64

class DS(Dataset):
    def __init__(self, idx):
        self.idx=idx
    def __len__(self):
        return len(self.idx)
    def __getitem__(self,i):
        k=self.idx[i]
        return torch.tensor(Xn[k-win:k],dtype=torch.float32), torch.tensor(Ylog[k],dtype=torch.float32)

idx=np.arange(win,N)
rng=np.random.default_rng(2)
rng.shuffle(idx)
split=int(0.8*len(idx))
train_idx=idx[:split]
val_idx=idx[split:]

train_loader=DataLoader(DS(train_idx),batch_size=128,shuffle=True)
val_loader=DataLoader(DS(val_idx),batch_size=128)

class LSTMQR(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(7,64,2,batch_first=True,dropout=0.1)
        self.fc=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,2))
    def forward(self,x):
        y,_=self.lstm(x)
        return self.fc(y[:,-1,:])

device="cuda" if torch.cuda.is_available() else "cpu"
model=LSTMQR().to(device)
opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
loss_fn=nn.MSELoss()

for ep in range(1,81):
    model.train()
    tr=0.0
    for xb,yb in train_loader:
        xb,yb=xb.to(device),yb.to(device)
        opt.zero_grad()
        loss=loss_fn(model(xb),yb)
        loss.backward()
        opt.step()
        tr+=loss.item()*len(xb)
    tr/=len(train_idx)

    model.eval()
    va=0.0
    with torch.no_grad():
        for xb,yb in val_loader:
            xb,yb=xb.to(device),yb.to(device)
            va+=loss_fn(model(xb),yb).item()*len(xb)
    va/=len(val_idx)

    if ep%10==0:
        print(f"epoch={ep:03d} train={tr:.6f} val={va:.6f}")

save_path=f"{outdir}/lstm_qr_20level.pt"
torch.save({
    "model_state":model.state_dict(),
    "x_mean":xm,
    "x_std":xs,
    "win":win,
    "input_cols":["dt","z","q_pred","qdot_pred","innovation","delta_innovation","u"],
    "target_cols":["Q_true","R_true"]
},save_path)

print("Saved:",save_path)
