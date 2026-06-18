import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, json
from scipy.linalg import solve_discrete_are

base="/home/suleiman/joint2_clean_project"
data_file=f"{base}/results/offline_20levels/joint2_20level_dataset.csv"
lstm_file=f"{base}/results/offline_20levels/all_results.csv"
outdir=f"{base}/results/lqr_lqg_offline"
os.makedirs(outdir,exist_ok=True)

df=pd.read_csv(data_file)
lstm=pd.read_csv(lstm_file)

t=df["t"].to_numpy()
q_ref=df["q_true"].to_numpy()
qdot_ref=df["qdot_true"].to_numpy()
z=df["z"].to_numpy()
Q_hat=lstm["Q_hat"].to_numpy()
R_hat=lstm["R_hat"].to_numpy()
N=len(df)

dt=float(np.median(np.diff(t)))

A=np.array([[1.0,dt],[0.0,1.0]])
B=np.array([[0.5*dt**2],[dt]])
H=np.array([[1.0,0.0]])

# LQR weights
Q_lqr=np.diag([100.0,1.0])
R_lqr=np.array([[0.01]])

P_lqr=solve_discrete_are(A,B,Q_lqr,R_lqr)
K_lqr=np.linalg.inv(B.T@P_lqr@B+R_lqr)@(B.T@P_lqr@A)

u_max=2.0

def simulate(method):
    x_true=np.array([[q_ref[0]],[qdot_ref[0]]])
    x_est=np.array([[z[0]],[0.0]])
    P=np.diag([0.01,1.0])

    q_log=[]
    qdot_log=[]
    qhat_log=[]
    u_log=[]
    err_log=[]

    for k in range(N):
        x_ref=np.array([[q_ref[k]],[qdot_ref[k]]])

        if method=="LQR_true":
            x_ctrl=x_true
        else:
            x_ctrl=x_est

        u=float(-K_lqr@(x_ctrl-x_ref))
        u=float(np.clip(u,-u_max,u_max))

        # true plant
        x_true=A@x_true+B*u

        # measurement from dataset
        zk=z[k]

        if method=="LQG_static_KF":
            Qk=1e-6*np.eye(2)
            Rk=np.array([[np.median(df["R_true"])]])
        elif method=="LQG_LSTM_KF":
            Qk=max(Q_hat[k],1e-10)*np.eye(2)
            Rk=np.array([[max(R_hat[k],1e-10)]])
        else:
            Qk=1e-6*np.eye(2)
            Rk=np.array([[np.median(df["R_true"])]])

        # estimator prediction uses same control input
        x_pred=A@x_est+B*u
        P_pred=A@P@A.T+Qk

        y=np.array([[zk]])-H@x_pred
        S=H@P_pred@H.T+Rk
        Kf=P_pred@H.T@np.linalg.inv(S)

        x_est=x_pred+Kf@y
        I=np.eye(2)
        P=(I-Kf@H)@P_pred@(I-Kf@H).T+Kf@Rk@Kf.T

        q_log.append(x_true[0,0])
        qdot_log.append(x_true[1,0])
        qhat_log.append(x_est[0,0])
        u_log.append(u)
        err_log.append(x_true[0,0]-q_ref[k])

    q_log=np.array(q_log)
    qdot_log=np.array(qdot_log)
    qhat_log=np.array(qhat_log)
    u_log=np.array(u_log)
    err_log=np.array(err_log)

    return {
        "method":method,
        "q":q_log,
        "qdot":qdot_log,
        "qhat":qhat_log,
        "u":u_log,
        "err":err_log,
        "metrics":{
            "method":method,
            "tracking_rmse_q":float(np.sqrt(np.mean(err_log**2))),
            "control_energy":float(np.mean(u_log**2)),
            "max_abs_u":float(np.max(np.abs(u_log)))
        }
    }

methods=["LQR_true","LQG_static_KF","LQG_LSTM_KF"]
runs=[simulate(m) for m in methods]

summary=pd.DataFrame([r["metrics"] for r in runs])
summary.to_csv(f"{outdir}/lqr_lqg_comparison.csv",index=False)

res=pd.DataFrame({"t":t,"q_ref":q_ref,"qdot_ref":qdot_ref})
for r in runs:
    name=r["method"]
    res[f"q_{name}"]=r["q"]
    res[f"qhat_{name}"]=r["qhat"]
    res[f"u_{name}"]=r["u"]
    res[f"err_{name}"]=r["err"]
res.to_csv(f"{outdir}/lqr_lqg_results.csv",index=False)

plt.figure(figsize=(10,5))
plt.plot(t,q_ref,label="reference")
for r in runs:
    plt.plot(t,r["q"],label=r["method"])
plt.xlabel("Time [s]")
plt.ylabel("Joint 2 position [rad]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/lqr_lqg_tracking.png",dpi=200)

plt.figure(figsize=(10,4))
for r in runs:
    plt.plot(t,r["err"],label=r["method"])
plt.xlabel("Time [s]")
plt.ylabel("Tracking error [rad]")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/lqr_lqg_tracking_error.png",dpi=200)

plt.figure(figsize=(10,4))
for r in runs:
    plt.plot(t,r["u"],label=r["method"])
plt.xlabel("Time [s]")
plt.ylabel("Control input")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f"{outdir}/lqr_lqg_control_input.png",dpi=200)

print("SUMMARY")
print(summary.to_string(index=False))
print("Saved:",outdir)
