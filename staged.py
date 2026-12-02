import warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,itertools
import train_submit_v3 as t
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
tr=pd.read_csv('C:\\Users\\ASUS\\projects\\ai\\train.csv');y=tr.fault_type.map({c:i for i,c in enumerate(t.CLASSES)}).values
MOT,NOR,SEN,SLP=0,1,2,3;NAME={0:'motor',2:'sensor',3:'slip'}
def feats(trn,tst):
    nom=t.Nominal().fit(trn);mk=lambda d:pd.concat([nom.residuals(d),t.cond(d)[t.DUM],d[t.OPS],t.indicators(d)],axis=1)
    A,B=mk(trn),mk(tst);med=A.median();return A.fillna(med),B.fillna(med)
LRm=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=5000))
# feature subsets ("strongest features of each class")
OWN={MOT:['motor_current_a_res','motor_temp_c_res','vibration_rms_res','battery_voltage_v_res'],
     SLP:['wheel_slip_ratio_res','odom_residual_m_res','imu_yaw_std_res','encoder_disagreement_res','b_wheel_slip_ratio'],
     SEN:['lidar_quality_res','odom_residual_m_res','imu_yaw_std_res','encoder_disagreement_res','b_lidar_quality']}
TOP1={MOT:['motor_current_a_res'],SLP:['wheel_slip_ratio_res'],SEN:['lidar_quality_res']}
ORDERS=list(itertools.permutations([MOT,SEN,SLP]))
def stage_models(A,B,ya,cols):
    """probability of class k vs the classes still in play, for every (k, classes removed so far)"""
    P={}
    for order in ORDERS:
        keep=np.ones(len(ya),bool)
        for pos,k in enumerate(order):
            key=(k,order[:pos])
            if key not in P:
                c=cols[k] if cols else list(A.columns)
                P[key]=LRm().fit(A.loc[keep,c],(ya[keep]==k).astype(int)).predict_proba(B[c])[:,1]
            keep&=(ya!=k)
    return P
def run(cols=None,seeds=(0,1)):
    out={'flat':[]};best={};nat={}
    for sd in seeds:
        PP={};flat=np.zeros((len(tr),4))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=sd).split(tr,y):
            A,B=feats(tr.iloc[a],tr.iloc[b]);flat[b]=LRm().fit(A,y[a]).predict_proba(B)
            for key,v in stage_models(A,B,y[a],cols).items(): PP.setdefault(key,np.zeros(len(tr)))[b]=v
        out['flat'].append(f1_score(y,flat.argmax(1),average='macro'))
        G=np.linspace(0.25,0.75,5)
        for order in ORDERS:
            def pred(ts):
                p=np.full(len(y),NOR)
                for pos in range(2,-1,-1):   # later stages first so earlier stages override
                    k=order[pos];p=np.where(PP[(k,order[:pos])]>ts[pos],k,p)
                return p
            nat.setdefault(order,[]).append(f1_score(y,pred((.5,.5,.5)),average='macro'))
            best.setdefault(order,[]).append(max(f1_score(y,pred(ts),average='macro') for ts in itertools.product(G,G,G)))
    return np.mean(out['flat']),{o:(np.mean(nat[o]),np.mean(best[o])) for o in ORDERS}

