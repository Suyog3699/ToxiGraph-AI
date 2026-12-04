"""Load a trusted local model and explain a single molecular prediction."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import rdkit
from rdkit.Chem.Scaffolds import MurckoScaffold
from src.features import describe
ROOT=Path(__file__).resolve().parents[1]

def load_model():
    bundle=joblib.load(ROOT/'models/predictor.joblib')
    if bundle['rdkit_version']!=rdkit.__version__:
        raise RuntimeError('RDKit version differs from training. Install the pinned dependencies.')
    return bundle

def predict(smiles,bundle):
    mol,canonical,values=describe(smiles)
    frame=pd.DataFrame([values]).reindex(columns=bundle['columns'])
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Some required descriptors are unavailable for this molecule.')
    # Apply the exact feature order and scaler saved during training.
    x=bundle['scaler'].transform(frame) if bundle['scaler'] is not None else frame.to_numpy()
    model=bundle['model']; score=float(model.predict_proba(x)[0,1])
    scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    outside=(frame.iloc[0]<bundle['training_min'])|(frame.iloc[0]>bundle['training_max'])
    # A range check is a warning, not a calibrated uncertainty estimate.
    return dict(mol=mol,canonical=canonical,score=score,active=score>=bundle['threshold'],scaffold=scaffold,seen=scaffold in bundle['training_scaffolds'],outside=list(outside[outside].index),frame=frame,x=x)

def explain(result,bundle):
    # Native XGBoost contributions are exact TreeSHAP values on the log-odds scale.
    model=bundle['model']; x=result['x']
    if bundle['model_name']=='XGBoost':
        from xgboost import DMatrix
        values=model.get_booster().predict(DMatrix(x),pred_contribs=True)[0,:-1]
        label='TreeSHAP contribution (log-odds)'
    elif bundle['model_name']=='Logistic Regression':
        values=model.coef_[0]*x[0]; label='Linear contribution (log-odds, relative to scaled zero)'
    else:
        # Global importance is not a local explanation; label it explicitly.
        values=model.feature_importances_; label='Global impurity importance (not local SHAP)'
    return pd.Series(values,index=bundle['columns']).sort_values(key=abs,ascending=False).head(12),label
