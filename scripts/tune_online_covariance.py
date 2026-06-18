import pandas as pd
import numpy as np
from scipy.stats import chi2
import json, os

f="/home/suleiman/joint2_clean_project/online_joint2_lstm_kf.csv"
outdir="/home/suleiman/joint2_clean_project/results/online_lstm_kf"
df=pd.read_csv(f)

t=df["t"].to_numpy()
z=df["q2_meas"].to_numpy()
q_true=df["q2_true"].to_numpy()
qdot_true=np.gradient(q_true,t)
Q_hat0=df["Q_hat"].to_numpy()
R_hat0=df["R_hat"].to_numpy()

H=np.array([[1.0,0.0]])
nis_low,nis_high=chi2.ppf([0.025,0.975],df=1)
nees_low,nees_high=chi2.ppf([0.025,0.975],df=2)

def run(q_scale,r_scale):
    x=np.array([[z[0]],[0.0]])
    P=np.diag([0.01,1.0])
    q_est=[]; qdot_est=[]; nis=[]; nees=[]

    for k in range(len(df)):
        dt=np.median(np.diff(t)) if k==0 else max(t[k]-t[k-1],1e-6)
        A=np.array([[1.0,dt],[0.0,1.0]])

        Q=max(Q_hat0[k]*q_scale,1e-10)*np.eye(2)
        R=np.array([[max(R_hat0[k]*r_scale,1e-10)]])

        x_pred=A@x
        P_pred=A@P@A.T+Q

        y=np.array([[z[k]]])-H@x_pred
        S=H@P_pred@H.T+R
        K=P_pred@H.T@np.linalg.inv(S)

        x=x_pred+K@y
        I=np.eye(2)
        P=(I-K@H)@P_pred@(I-K@H).T+K@R@K.T

        q_est.append(x[0,0])
        qdot_est.append(x[1,0])
        nis.append((y.T@np.linalg.inv(S)@y).item())

        e=np.array([[q_true[k]],[qdot_true[k]]])-x
        nees.append((e.T@np.linalg.inv(P)@e).item())

    q_est=np.array(q_est); qdot_est=np.array(qdot_est)
    nis=np.array(nis); nees=np.array(nees)

    return {
        "Q_scale": q_scale,
        "R_scale": r_scale,
        "rmse_q": float(np.sqrt(np.mean((q_est-q_true)**2))),
        "rmse_qdot": float(np.sqrt(np.mean((qdot_est-qdot_true)**2))),
        "mean_NIS": float(np.mean(nis)),
        "mean_NEES": float(np.mean(nees)),
        "NIS_95_coverage_percent": float(np.mean((nis>=nis_low)&(nis<=nis_high))*100),
        "NEES_95_coverage_percent": float(np.mean((nees>=nees_low)&(nees<=nees_high))*100),
    }

candidates=[]
for q_scale in [0.5,1.0,2.0,5.0,10.0]:
    for r_scale in [1.0,1.25,1.5,1.75,2.0,2.5,3.0]:
        m=run(q_scale,r_scale)
        score=abs(m["mean_NIS"]-1.0) + 0.01*abs(m["NIS_95_coverage_percent"]-95.0)
        m["score"]=score
        candidates.append(m)

best=min(candidates,key=lambda x:x["score"])

with open(f"{outdir}/online_calibrated_best_metrics.json","w") as fp:
    json.dump(best,fp,indent=4)

print("BEST CALIBRATION")
print(json.dumps(best,indent=4))
