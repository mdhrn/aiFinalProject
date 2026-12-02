"""v3 - final model. Blend of
  (a) logistic regression on nominal-model residuals + covariates (speed/payload/ambient) + clip indicators, one model per missing pattern
  (b) generative classifier matched to the simulator: censored (Tobit) Gaussians for clipped sensors, correlated Gaussian motor block,
      covariate-dependent class prior.
Run: python train_submit_v3.py   (needs numpy, pandas, scikit-learn, scipy)
"""
import os, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, log_loss, classification_report, confusion_matrix
warnings.filterwarnings('ignore')
WIN = r'C:\Users\ASUS\projects\ai'
DATA_DIR = WIN if os.path.exists(os.path.join(WIN,'train.csv')) else ('/mnt/user-data/uploads' if os.path.exists('/mnt/user-data/uploads/train.csv') else '.')
CLASSES = ['motor_fault','normal','sensor_fault','wheel_slip']
OPS = ['commanded_speed_mps','payload_kg','ambient_temp_c']
SIG = ['motor_current_a','motor_temp_c','vibration_rms','battery_voltage_v','wheel_slip_ratio','odom_residual_m','imu_yaw_std','lidar_quality','encoder_disagreement']

DUM = ['terrain_asphalt','terrain_gravel','terrain_indoor','terrain_wet_ground','robot_type_differential','robot_type_four_wheel','robot_type_skid_steer']

def cond(df):
    return pd.concat([df[OPS], pd.get_dummies(df[['terrain','robot_type']], dtype=float).reindex(columns=DUM, fill_value=0)], axis=1)

class Nominal:
    def fit(self, tr):
        nm = tr[tr.fault_type=='normal']; C = cond(nm); self.m = {}
        for t in SIG:
            ok = nm[t].notna(); self.m[t] = LinearRegression().fit(C[ok], nm.loc[ok, t])
        return self
    def residuals(self, df):
        C = cond(df)
        return pd.DataFrame({t+'_res': df[t]-self.m[t].predict(C) for t in SIG}, index=df.index)

BND = {'wheel_slip_ratio':('lo',0.0),'odom_residual_m':('lo',0.0),'encoder_disagreement':('lo',0.0),'imu_yaw_std':('lo',0.002),'lidar_quality':('hi',1.0)}
def indicators(df):
    D = {}
    for c,(k,v) in BND.items():
        D['b_'+c] = ((df[c]<=v) if k=='lo' else (df[c]>=v)).astype(float).where(df[c].notna())
    return pd.DataFrame(D, index=df.index)

def lr_fit_predict(trn, tst, C=1.0):
    nom = Nominal().fit(trn)
    mk = lambda d: pd.concat([nom.residuals(d), cond(d)[DUM], d[OPS], indicators(d)], axis=1)
    Xa, Xb = mk(trn), mk(tst)
    ya = trn.fault_type.map({c:i for i,c in enumerate(CLASSES)}).values
    keys = Xb.isna().apply(lambda r: tuple(r.values), axis=1); P = np.zeros((len(tst),4))
    for k in set(keys):
        idx = np.where(keys==k)[0]; obs = [c for c,m in zip(Xb.columns,k) if not m]; ok = Xa[obs].notna().all(axis=1).values
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(Xa.loc[ok,obs], ya[ok]); P[idx] = m.predict_proba(Xb.iloc[idx][obs])
    return P

CEN={'wheel_slip_ratio':('lo',0.0),'odom_residual_m':('lo',0.0),'encoder_disagreement':('lo',0.0),'imu_yaw_std':('lo',0.002),'lidar_quality':('hi',1.0)}
MOTOR=['motor_current_a','motor_temp_c','vibration_rms','battery_voltage_v']
SC={'commanded_speed_mps':(1.2,0.6),'payload_kg':(6.0,3.5),'ambient_temp_c':(28.0,4.5)}
def Z(df):
    X=pd.DataFrame({c:(df[c]-m)/s for c,(m,s) in SC.items()})
    for d in ['terrain_gravel','terrain_indoor','terrain_wet_ground','robot_type_four_wheel','robot_type_skid_steer']:
        X[d]=cond(df)[d]
    return X.values
class Gen:
    def __init__(s,shared_sigma=False,prior_C=10.0,cls_slope=False): s.ss=shared_sigma;s.pc=prior_C;s.cs=cls_slope
    def _nll(s,th,X,yc,x,kind,bd,K=4):
        p=X.shape[1]
        if s.cs: B=th[:p*K].reshape(K,p);off=p*K
        else: B=np.tile(th[:p],(K,1));off=p
        d=th[off:off+K];ls=th[off+K:off+K+K] if not s.ss else np.repeat(th[off+K],K)
        m=(X*B[yc]).sum(1)+d[yc];sg=np.exp(ls[yc]);zz=(x-m)/sg
        cen=(x<=bd) if kind=='lo' else (x>=bd)
        ll=np.where(cen,log_ndtr((bd-m)/sg) if kind=='lo' else log_ndtr((m-bd)/sg),-0.5*zz**2-np.log(sg)-0.9189385)
        return -ll.sum()
    def fit(s,tr):
        s.tr=tr;yc=tr.fault_type.map({c:i for i,c in enumerate(CLASSES)}).values;X=Z(tr);p=X.shape[1];s.p=p
        s.par={}
        for f,(kind,bd) in CEN.items():
            ok=tr[f].notna().values;x=tr[f].values[ok]
            # init from OLS
            k=4;th0=np.r_[np.zeros(p*(k if s.cs else 1)),[x[yc[ok]==c].mean() for c in range(k)],np.log(np.full(1 if s.ss else k,x.std()))]
            r=minimize(s._nll,th0,args=(X[ok],yc[ok],x,kind,bd),method='L-BFGS-B',options=dict(maxiter=300))
            s.par[f]=r.x
        # motor block: OLS with class intercepts + shared slopes, pooled residual covariance
        D=np.hstack([X,np.eye(4)[yc]]);s.mb={}
        R=np.full((len(tr),len(MOTOR)),np.nan);s.beta={}
        for j,f in enumerate(MOTOR):
            ok=tr[f].notna().values;b=np.linalg.lstsq(D[ok],tr[f].values[ok],rcond=None)[0];s.beta[f]=b;R[ok,j]=tr[f].values[ok]-D[ok]@b
        s.S=pd.DataFrame(R).cov().values  # pairwise-complete
        # prior
        Cv=np.hstack([X,]);s.prior=make_pipeline(StandardScaler(),LogisticRegression(C=s.pc,max_iter=5000)).fit(Cv,yc)
        return s
    def predict_proba(s,df):
        X=Z(df);n=len(df);L=np.zeros((n,4))
        for f,(kind,bd) in CEN.items():
            th=s.par[f];p=s.p;K=4
            if s.cs: B=th[:p*K].reshape(K,p);off=p*K
            else: B=np.tile(th[:p],(K,1));off=p
            d=th[off:off+K];ls=th[off+K:off+2*K] if not s.ss else np.repeat(th[off+K],K)
            x=df[f].values;obs=~np.isnan(x)
            for c in range(4):
                m=X@B[c]+d[c];sg=np.exp(ls[c]);xx=np.where(obs,x,0.0)
                cen=(xx<=bd) if kind=='lo' else (xx>=bd)
                ll=np.where(cen,log_ndtr((bd-m)/sg) if kind=='lo' else log_ndtr((m-bd)/sg),-0.5*((xx-m)/sg)**2-np.log(sg)-0.9189385)
                L[:,c]+=np.where(obs,ll,0.0)
        D0=np.hstack([X,np.eye(4)[[0]*n]])  # placeholder for shape
        M=np.column_stack([df[f].values for f in MOTOR]);obsM=~np.isnan(M)
        for c in range(4):
            Dc=np.hstack([X,np.tile(np.eye(4)[c],(n,1))]);mu=np.column_stack([Dc@s.beta[f] for f in MOTOR]);res=M-mu
            keys=[tuple(r) for r in obsM];
            for k in set(keys):
                idx=[i for i,kk in enumerate(keys) if kk==k];cols=[j for j,o in enumerate(k) if o]
                if not cols: continue
                S=s.S[np.ix_(cols,cols)];Si=np.linalg.inv(S);r=res[np.ix_(idx,cols)]
                L[idx,c]+=-0.5*np.einsum('ij,jk,ik->i',r,Si,r)-0.5*np.linalg.slogdet(S)[1]-0.9189385*len(cols)
        lp=np.log(np.clip(s.prior.predict_proba(X),1e-12,1))
        A=L+lp;return np.exp(A-logsumexp(A,axis=1,keepdims=True))



def gen_fit_predict(trn, tst): return Gen(shared_sigma=True).fit(trn).predict_proba(tst)
def blend_fit_predict(trn, tst): return 0.5*gen_fit_predict(trn, tst) + 0.5*lr_fit_predict(trn, tst)

if __name__ == '__main__':
    tr = pd.read_csv(os.path.join(DATA_DIR,'train.csv')); te = pd.read_csv(os.path.join(DATA_DIR,'test.csv'))
    y = tr.fault_type.map({c:i for i,c in enumerate(CLASSES)}).values
    res = []
    for sd in (0,1):
        P = np.zeros((len(tr),4))
        for a,b in StratifiedKFold(5, shuffle=True, random_state=sd).split(tr, y): P[b] = blend_fit_predict(tr.iloc[a], tr.iloc[b])
        res.append((f1_score(y,P.argmax(1),average='macro'), log_loss(y,P))); print(f'seed {sd}: macro-F1={res[-1][0]:.4f} logloss={res[-1][1]:.4f}', flush=True)
    print(classification_report(y, P.argmax(1), target_names=CLASSES, digits=3))
    print(pd.DataFrame(confusion_matrix(y,P.argmax(1)), index=CLASSES, columns=CLASSES))
    Pte = blend_fit_predict(tr, te); pred = np.array(CLASSES)[Pte.argmax(1)]
    ss = pd.read_csv(os.path.join(DATA_DIR,'sample_submission.csv'))
    sub = pd.DataFrame({'Id': te.Id, 'fault_type': pred}).set_index('Id').loc[ss.Id].reset_index()
    assert list(sub.columns)==list(ss.columns) and len(sub)==len(ss) and sub.fault_type.isin(CLASSES).all() and sub.Id.is_unique
    sub.to_csv('submission_v3_blend.csv', index=False); np.save('test_probabilities.npy', Pte)
    print('saved submission_v3_blend.csv'); print(sub.fault_type.value_counts(normalize=True).round(3).to_dict())
