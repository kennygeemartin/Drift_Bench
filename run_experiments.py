"""XAI-DriftBench: reproducible offline benchmark on three public sklearn datasets.
IMPORTANT: Synthetic drift tests are stress tests, not naturally observed temporal drift.
The monitor explains uncalibrated base model outputs; temperature-scaled predictions
are assessed for calibration. Training, calibration, and evaluation sets are disjoint.
"""
from pathlib import Path
import json, time, platform, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer,load_wine,load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import sklearn, shap, scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent; FIG=ROOT/'figures'; RES=ROOT/'results'
FIG.mkdir(exist_ok=True);RES.mkdir(exist_ok=True)
SEEDS=[42,123,2026]; MODELS=['Logistic Regression','Random Forest','Extra Trees'];DRIFTS=['covariate','prior','gradual','concept']; STEPS=list(range(7))
N_EXPL=32; N_BOOT=100; RNG=np.random.default_rng(20261104)
DATASETS={'Breast cancer':load_breast_cancer,'Wine':load_wine,'Digits':load_digits}

def calibrate(p,temperature):
    return softmax(np.log(np.clip(p,1e-12,1))/temperature,axis=1)

def ece(p,y,bins=10):
    conf=p.max(axis=1);corr=(p.argmax(axis=1)==y).astype(float)
    boundaries=np.linspace(0,1,bins+1);val=0.
    for j in range(bins):
        m=(conf>=boundaries[j])&(conf<(boundaries[j+1] if j<bins-1 else 1+1e-9))
        if m.any():val+=m.mean()*abs(corr[m].mean()-conf[m].mean())
    return float(val)

def metrics(p,y):
    pred=p.argmax(axis=1); oh=np.eye(p.shape[1])[y]
    return {'accuracy':accuracy_score(y,pred), 'balanced_accuracy':balanced_accuracy_score(y,pred),
        'macro_f1':f1_score(y,pred,average='macro',zero_division=0),
        'ece':ece(p,y), 'brier':float(np.mean(np.sum((p-oh)**2,axis=1))),
        'confidence':float(p.max(axis=1).mean())}

def make_model(name, seed):
    if name=='Logistic Regression':return make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=3000,random_state=seed))
    if name=='Random Forest':return RandomForestClassifier(n_estimators=60,max_depth=8,min_samples_leaf=2,n_jobs=1,random_state=seed)
    return ExtraTreesClassifier(n_estimators=60,max_depth=8,min_samples_leaf=2,n_jobs=1,random_state=seed)

class Explanations:
    def __init__(self,model,name,X_train):
        self.name=name;self.model=model
        if name=='Logistic Regression':
            self.explainer=shap.LinearExplainer(model[-1], model[0].transform(X_train))
        else: self.explainer=shap.TreeExplainer(model)
    def explain(self,X):
        src=self.model[0].transform(X) if self.name=='Logistic Regression' else X
        vals=np.asarray(self.explainer.shap_values(src))
        if vals.ndim==2:vals=vals[:,:,None]
        assert vals.shape[0]==len(X) and vals.shape[1]==X.shape[1],vals.shape
        cls=self.model.predict_proba(X).argmax(axis=1)
        # For each observation, monitor only the model-selected class explanation.
        return vals[np.arange(len(X)),:,np.where(vals.shape[2] == 1, 0, cls)]

def signature(phi):
    a=np.abs(phi).mean(axis=0);return a/(a.sum()+1e-12)

def ex_shift(ref,arr):return float(0.5*np.abs(ref-arr).sum())

def feat_shift(Xref,X,loc,scale):
    return float(np.sqrt(np.mean(((np.mean(X,axis=0)-np.mean(Xref,axis=0))/scale)**2)))

def make_window(X,y,kind,t,seed,idx,scale, lower,upper):
    rs=np.random.default_rng(seed+1009*t+{'covariate':1,'prior':2,'gradual':3,'concept':4}[kind])
    if t<3:return X.copy(),y.copy()
    s=(t-2)/4
    a=X.copy();b=y.copy();k=int(y.max())+1
    if kind=='prior':
        # Boost originally smallest class, retaining p(x|y) in the empirical pool.
        counts=np.bincount(y,minlength=k)
        target=np.argmin(counts)
        weights=np.ones(k);weights[target]=np.exp(3*s)
        probs=weights[y]; probs=probs/probs.sum()
        drawn=rs.choice(len(y),size=len(y),replace=True,p=probs)
        return a[drawn],b[drawn]
    if kind in ('covariate','gradual'):
        z=1.2 if kind=='covariate' else 1.2*s
        a[:,idx]=a[:,idx]+z*scale[idx]
        if kind=='gradual': a[:,idx]+=rs.normal(0,0.12*s*scale[idx],size=a[:,idx].shape)
        # Clip to observed (training-only) per-feature limits expanded modestly.
        a=np.clip(a,lower-0.75*scale,upper+0.75*scale)
        return a,b
    # Conditional concept switch at unchanged x. This is a synthetic label-rule intervention.
    # Reassign a deterministic top-feature-quantile subset to next class.
    order=np.argsort(a[:,idx[0]]);eligible=order[int(0.5*len(order)):]
    cnt=int(round(len(eligible)*0.7*s));selected=eligible[-cnt:] if cnt>0 else np.array([],int)
    b[selected]=(b[selected]+1)%k
    return a,b

def run():
    tic=time.time(); rows=[]; base=[]; alerts=[]; fidelity=[]; configs=[]
    for dname,func in DATASETS.items():
        data=func();X=np.asarray(data.data,dtype=float);y=np.asarray(data.target,dtype=int)
        for seed in SEEDS:
            x_tr,x_tmp,y_tr,y_tmp=train_test_split(X,y,test_size=.40,random_state=seed,stratify=y)
            x_val,x_te,y_val,y_te=train_test_split(x_tmp,y_tmp,test_size=.50,random_state=seed+1,stratify=y_tmp)
            std=x_tr.std(axis=0);std=np.where(std>1e-9,std,1.)
            lower=x_tr.min(axis=0);upper=x_tr.max(axis=0)
            for mname in MODELS:
                model=make_model(mname,seed);model.fit(x_tr,y_tr)
                pvraw=model.predict_proba(x_val)
                temp=float(minimize_scalar(lambda logt:log_loss(y_val,calibrate(pvraw,np.exp(logt)),labels=np.arange(pvraw.shape[1])),bounds=(-2.3,2.3),method='bounded').x)
                T=float(np.exp(temp))
                p0=calibrate(model.predict_proba(x_te),T)
                pval=calibrate(pvraw,T)
                expl=Explanations(model,mname,x_tr)
                nr=min(N_EXPL,len(x_val),len(x_te))
                # Fixed explanation background and two distinct sample collections.
                ref_idx=np.random.default_rng(seed+17).choice(len(x_val),size=nr,replace=False)
                x_ref=x_val[ref_idx];p_ref=pval[ref_idx]
                phi_ref=expl.explain(x_ref);g_ref=signature(phi_ref)
                top_count=max(1,int(np.ceil(X.shape[1]*0.20)))
                chosen=np.argsort(-g_ref)[:top_count]
                # Calibrate unsupervised thresholds by independent bootstrap from reference.
                rsg=np.random.default_rng(seed+117)
                null_ex=[];null_x=[];null_p=[]
                for _ in range(N_BOOT):
                    z=rsg.choice(nr,size=nr,replace=True)
                    z2=rsg.choice(nr,size=nr,replace=True)
                    # Independent pseudo-windows account for uncertainty in both
                    # the baseline and the incoming monitoring window.
                    null_ex.append(ex_shift(signature(phi_ref[z]),signature(phi_ref[z2])))
                    null_x.append(feat_shift(x_ref[z],x_ref[z2],np.mean(x_ref,axis=0),std))
                    null_p.append(abs(float(p_ref[z].max(axis=1).mean()-p_ref[z2].max(axis=1).mean())))
                thresh_ex=float(np.quantile(null_ex,.95));thresh_x=float(np.quantile(null_x,.95));thresh_p=float(np.quantile(null_p,.95))
                b=metrics(p0,y_te);b.update(dataset=dname,model=mname,seed=seed,n_train=len(y_tr),n_val=len(y_val),n_test=len(y_te),temperature=T,raw_ece=ece(model.predict_proba(x_te),y_te));base.append(b)
                configs.append(dict(dataset=dname,model=mname,seed=seed, n_train=len(y_tr),n_val=len(y_val),n_test=len(y_te),n_features=X.shape[1],n_classes=len(set(y)),top_feature_indexes=chosen.tolist(),thr_esi=thresh_ex,thr_x=thresh_x,thr_p=thresh_p,temperature=T))
                for kind in DRIFTS:
                    runseq=[]
                    for t in STEPS:
                        xa,ya=make_window(x_te,y_te,kind,t,seed,chosen,std,lower,upper)
                        pp=calibrate(model.predict_proba(xa),T)
                        r=metrics(pp,ya)
                        rsidx=np.random.default_rng(seed+5433+t).choice(len(xa),size=nr,replace=False)
                        phi=expl.explain(xa[rsidx]);exs=ex_shift(g_ref,signature(phi))
                        xscore=feat_shift(x_ref,xa[rsidx],np.mean(x_ref,axis=0),std)
                        pscore=abs(float(pp.max(axis=1).mean()-p_ref.max(axis=1).mean()))
                        r.update(dataset=dname,model=mname,seed=seed,drift=kind,step=t,
                            ex_shift=exs,ESI=1-exs,feature_shift=xscore,confidence_shift=pscore,
                            alarm_esi=exs>thresh_ex,alarm_feature=xscore>thresh_x,alarm_confidence=pscore>thresh_p,
                            delta_accuracy=r['accuracy']-b['accuracy'],delta_ece=r['ece']-b['ece'], n=len(ya))
                        rows.append(r);runseq.append(r)
                    # Event-time accuracy/calibration breach and early alarms; each scenario independent.
                    breach=next((u['step'] for u in runseq if u['step']>=3 and (u['accuracy']<=b['accuracy']-.05 or u['ece']>=b['ece']+.05)),None)
                    ent={'dataset':dname,'model':mname,'seed':seed,'drift':kind,'breach_step':breach}
                    for attr,suffix in [('alarm_esi','esi'),('alarm_feature','feature'),('alarm_confidence','confidence')]:
                        onset=next((u['step'] for u in runseq if u['step']>=3 and u[attr]),None)
                        ent['alarm_'+suffix+'_step']=onset
                        ent['early_'+suffix]=bool(breach is not None and onset is not None and onset<breach)
                    alerts.append(ent)
                # Holdout faithfulness: top 20% SHAP features versus random masking.
                evaln=min(30,len(x_te)); rr=np.random.default_rng(seed+990).choice(len(x_te),size=evaln,replace=False)
                xe=x_te[rr]; ph=expl.explain(xe); old=calibrate(model.predict_proba(xe),T)
                cls=old.argmax(axis=1); kk=max(1,int(np.ceil(X.shape[1]*.2)))
                xt=xe.copy();xr=xe.copy();rgen=np.random.default_rng(seed+413)
                for i in range(evaln):
                    top=np.argsort(-np.abs(ph[i]))[:kk]
                    rnd=rgen.choice(X.shape[1],size=kk,replace=False)
                    xt[i,top]=np.median(x_tr[:,top],axis=0)
                    xr[i,rnd]=np.median(x_tr[:,rnd],axis=0)
                pt=calibrate(model.predict_proba(xt),T);pr=calibrate(model.predict_proba(xr),T)
                fid={'dataset':dname,'model':mname,'seed':seed,'top_drop':float(np.mean(old[np.arange(evaln),cls]-pt[np.arange(evaln),cls])),
                   'random_drop':float(np.mean(old[np.arange(evaln),cls]-pr[np.arange(evaln),cls]))}
                fidelity.append(fid)
                print(f'{dname:14s} {str(seed):5s} {mname:22s} accuracy={b["accuracy"]:.3f} ECE={b["ece"]:.3f} ({time.time()-tic:.1f}s)',flush=True)
    df=pd.DataFrame(rows);bd=pd.DataFrame(base);ad=pd.DataFrame(alerts);fd=pd.DataFrame(fidelity)
    for name,obj in [('window_metrics',df),('baseline_metrics',bd),('alert_events',ad),('faithfulness',fd)]:obj.to_csv(RES/(name+'.csv'),index=False)
    (RES/'configuration.json').write_text(json.dumps({'seed_values':SEEDS,'explanation_samples':N_EXPL,'null_bootstraps':N_BOOT,'time_steps':STEPS,'threshold_quantile':.95,'drift_onset':3,'configuration':configs},indent=2))
    (RES/'software.json').write_text(json.dumps({'python':platform.python_version(),'scikit_learn':sklearn.__version__,'shap':shap.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__},indent=2))
    make_plots(df,bd,ad,fd)
    print('\nBASELINE SUMMARY');print(bd.groupby(['dataset','model'])[['accuracy','macro_f1','ece']].agg(['mean','std']).round(3).to_string())
    print('\nLAST WINDOW SUMMARY');print(df[df.step==6].groupby('drift')[['delta_accuracy','delta_ece','ESI','alarm_esi','alarm_feature','alarm_confidence']].mean().round(3).to_string())
    print('\nALERT EVENTS');print(ad.groupby('drift')[['early_esi','early_feature','early_confidence']].sum().to_string());print('elapsed seconds',time.time()-tic)

def make_plots(df,bd,ad,fd):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'figure.dpi':140})
    colors={'covariate':'#176d91','prior':'#c78820','gradual':'#1c846e','concept':'#a04758'}
    for dname in DATASETS:
        g=df[(df.dataset==dname)&(df.model=='Random Forest')].groupby(['drift','step'])[['ESI','accuracy','ece']].mean().reset_index()
        for field,ylabel,name in [('ESI','Explanation Stability Index','ESI'),('accuracy','Classification accuracy','Accuracy'),('ece','Expected calibration error','ECE')]:
            fig,ax=plt.subplots(figsize=(6.6,3.2))
            for drift in DRIFTS:
                s=g[g.drift==drift];ax.plot(s.step,s[field],'-o',linewidth=1.6,markersize=3,label=drift.capitalize(),color=colors[drift])
            ax.axvline(2.5,linestyle='--',color='#646b73',linewidth=.9)
            ax.set(xlabel='Synthetic time window',ylabel=ylabel,xlim=(0,6));ax.grid(alpha=.2)
            ax.legend(ncol=2,fontsize=7,loc='best');fig.tight_layout();fig.savefig(FIG/(dname.replace(' ','_')+'_'+name+'.png'),dpi=230);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.4))
    g=df[df.step==6].groupby('drift')[['alarm_esi','alarm_feature','alarm_confidence']].mean().reindex(DRIFTS)
    x=np.arange(len(DRIFTS));width=.24
    for j,(c,col) in enumerate([('alarm_esi','#176d91'),('alarm_feature','#1c846e'),('alarm_confidence','#c78820')]):ax.bar(x+(j-1)*width,g[c],width,label={'alarm_esi':'ESI','alarm_feature':'Feature shift','alarm_confidence':'Confidence shift'}[c],color=col)
    ax.set_xticks(x, [z.capitalize() for z in DRIFTS]);ax.set(ylabel='Alarm rate at window 6',ylim=(0,1.05));ax.legend(ncol=3,fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(FIG/'Detector_Comparison.png',dpi=230);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.6))
    vals=df[df.step==6]
    for drift in DRIFTS:
        q=vals[vals.drift==drift];ax.scatter(1-q.ESI,q.delta_ece,label=drift.capitalize(),alpha=.7,s=30)
    ax.set(xlabel='Explanation shift (1 - ESI)',ylabel='Change in expected calibration error');ax.axhline(0,color='gray',lw=.7);ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'Explanation_Calibration.png',dpi=230);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.3))
    means=fd.groupby('model')[['top_drop','random_drop']].mean().reindex(MODELS)
    x=np.arange(3);ax.bar(x-.16,means.top_drop,.3,label='Top-SHAP masking',color='#176d91');ax.bar(x+.16,means.random_drop,.3,label='Random masking',color='#c78820');ax.set_xticks(x,['Logistic regression','Random forest','Extra trees']);ax.set_ylabel('Mean probability decrease');ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout();fig.savefig(FIG/'Faithfulness_Masking.png',dpi=230);plt.close(fig)
if __name__=='__main__':run()
