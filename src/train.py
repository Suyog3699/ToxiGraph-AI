"""Train descriptor models using the original saved split assignments."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import rdkit, sklearn, xgboost
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix)
from xgboost import XGBClassifier
from src.features import describe
ROOT = Path(__file__).resolve().parents[1]

def metrics(y,p,t):
    pred=p>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,pred),Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred),Specificity=tn/(tn+fp),F1=f1_score(y,pred,zero_division=0),MCC=matthews_corrcoef(y,pred),ROC_AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

def candidates(y):
    ratio=(y==0).sum()/(y==1).sum()
    for weighted in [False,True]:
        w='balanced' if weighted else None
        for c in [.1,1,10]:
            yield 'Logistic Regression',weighted,LogisticRegression(C=c,max_iter=5000,class_weight=w,random_state=42)
        for depth in [None,12]:
            yield 'Random Forest',weighted,RandomForestClassifier(n_estimators=100,max_depth=depth,class_weight=w,random_state=42,n_jobs=4)
        for depth in [3,6]:
            yield 'XGBoost',weighted,XGBClassifier(n_estimators=100,max_depth=depth,scale_pos_weight=ratio if weighted else 1,random_state=42,n_jobs=4,eval_metric='logloss')

def main():
    data=pd.read_csv(ROOT/'data/tox21_mmp_cleaned.csv')
    columns=list(data.columns[3:])
    splits=pd.read_csv(ROOT/'data/split_assignments.csv',keep_default_na=False)
    data=data.merge(splits,on=['mol_id','canonical_smiles','SR-MMP'],validate='one_to_one')
    assert len(data)==len(splits)==5694
    # Recompute in the deployment RDKit version to avoid feature version drift.
    X=pd.DataFrame([describe(s)[2] for s in data.canonical_smiles])[columns]
    assert np.isfinite(X.to_numpy()).all()
    y=data['SR-MMP'].astype(int); rows=[]; finals=[]
    for split in ['random','scaffold']:
        tr,va,te=[data[split+'_split'].eq(k) for k in ['train','validation','test']]
        assert (tr.sum(),va.sum(),te.sum())==(4555,569,570)
        if split=='scaffold':
            groups=[set(data.loc[m,'scaffold']) for m in [tr,va,te]]
            assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i+1,3))
        # Fit filtering and scaling only on training molecules to prevent leakage.
        keep=VarianceThreshold().fit(X.loc[tr]).get_feature_names_out()
        corr=X.loc[tr,keep].corr().abs(); upper=corr.where(np.triu(np.ones(corr.shape),1).astype(bool))
        keep=[c for c in keep if not (upper[c]>=.90).any()]
        scaler=StandardScaler().fit(X.loc[tr,keep]); best={}
        for name,weighted,model in candidates(y[tr]):
            def transform(mask):
                return scaler.transform(X.loc[mask,keep]) if name=='Logistic Regression' else X.loc[mask,keep].to_numpy()
            model.fit(transform(tr),y[tr]); p=model.predict_proba(transform(va))[:,1]
            # AP selects the configuration; MCC selects the threshold on validation only.
            ap=average_precision_score(y[va],p)
            threshold=max(np.linspace(.05,.95,91),key=lambda t:(matthews_corrcoef(y[va],p>=t),-abs(t-.5)))
            row=dict(split=split,model=name,weighted=weighted,params=json.dumps(model.get_params(),default=str),threshold=float(threshold),**metrics(y[va],p,threshold))
            rows.append(row)
            if name not in best or ap>best[name][0]: best[name]=(ap,model,threshold,row)
        winner=max(best,key=lambda n:best[n][0]); print(split,winner,flush=True)
        # Model selection is complete before evaluating the held-out test set.
        for name,(ap,model,threshold,row) in best.items():
            xt=scaler.transform(X.loc[te,keep]) if name=='Logistic Regression' else X.loc[te,keep].to_numpy()
            p=model.predict_proba(xt)[:,1]
            finals.append(dict(split=split,model=name,selected_for_split=name==winner,threshold=float(threshold),**metrics(y[te],p,threshold)))
            if split=='scaffold' and name==winner:
                bundle=dict(model=model,model_name=name,columns=keep,scaler=scaler if name=='Logistic Regression' else None,threshold=float(threshold),validation=row,rdkit_version=rdkit.__version__,training_min=X.loc[tr,keep].min(),training_max=X.loc[tr,keep].max(),training_scaffolds=sorted(set(data.loc[tr,'scaffold'])))
                joblib.dump(bundle,ROOT/'models/predictor.joblib',compress=3)
    pd.DataFrame(rows).to_csv(ROOT/'results/tuning_validation.csv',index=False)
    pd.DataFrame(finals).to_csv(ROOT/'results/final_test.csv',index=False)
    (ROOT/'models/versions.json').write_text(json.dumps(dict(rdkit=rdkit.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__),indent=2))
if __name__=='__main__': main()
