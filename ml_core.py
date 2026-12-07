"""Train and compare leakage-safe predictive maintenance classifiers."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT=Path(__file__).resolve().parent
FEATURES=['Type','Air temperature [K]','Process temperature [K]','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']
LABEL='Machine failure'
MODEL_FILES=ROOT/'models'
def sample_frame(seed=42,n=1600):
    """Only for quick smoke tests; synthetic data, NOT UCI evaluation."""
    r=np.random.default_rng(seed)
    dtype=r.choice(['L','M','H'],n,p=[.5,.3,.2]);air=r.normal(300,2,n)
    process=air+10+r.normal(0,1,n)
    rpm=np.clip(r.normal(1540,230,n),900,3000)
    torque=np.clip(r.normal(40,11,n),5,85)
    wear=r.integers(0,255,n)
    risk=((process-air)>11.5).astype(int)+(torque>55).astype(int)+(wear>190).astype(int)+(rpm<1200).astype(int)
    odds=-4.7+1.4*risk+0.018*(wear-100)
    y=r.binomial(1,1/(1+np.exp(-odds)))
    return pd.DataFrame({'Type':dtype,'Air temperature [K]':air,'Process temperature [K]':process,'Rotational speed [rpm]':rpm,'Torque [Nm]':torque,'Tool wear [min]':wear,'Machine failure':y})
def load_dataset(demo=False):
    if demo:return sample_frame(), 'DEMO — generated synthetic data, not UCI'
    path=ROOT/'data'/'ai4i2020.csv'
    if not path.exists():
        raise FileNotFoundError('Missing data/ai4i2020.csv. Run: python data/download_data.py (or python train.py --demo).')
    df=pd.read_csv(path)
    missing=[c for c in FEATURES+[LABEL] if c not in df.columns]
    if missing:raise ValueError('Dataset columns missing: '+', '.join(missing))
    return df,'UCI AI4I 2020 synthetic industrial dataset'
def models():
    return {
        'logistic_regression':LogisticRegression(max_iter=1400,class_weight='balanced',random_state=42),
        'decision_tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=12,class_weight='balanced',random_state=42),
        'random_forest':RandomForestClassifier(n_estimators=120,max_depth=11,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=-1),
        'gradient_boosting':HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,l2_regularization=1.0,random_state=42),
    }
def train(demo=False):
    df,source=load_dataset(demo)
    X=df[FEATURES].copy(); y=df[LABEL].astype(int)
    if y.nunique()!=2:raise ValueError('Both failure and no-failure labels are required')
    Xtrain,Xtest,ytrain,ytest=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    MODEL_FILES.mkdir(exist_ok=True)
    reports={}
    prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Type']),('num',StandardScaler(),FEATURES[1:])])
    for name,estimator in models().items():
        pipe=Pipeline([('preprocess',prep),('classifier',estimator)])
        pipe.fit(Xtrain,ytrain)
        pred=pipe.predict(Xtest)
        probabilities=pipe.predict_proba(Xtest)[:,1]
        reports[name]={
            'accuracy':round(float(accuracy_score(ytest,pred)),4),
            'precision':round(float(precision_score(ytest,pred,zero_division=0)),4),
            'recall':round(float(recall_score(ytest,pred,zero_division=0)),4),
            'f1':round(float(f1_score(ytest,pred,zero_division=0)),4),
            'roc_auc':round(float(roc_auc_score(ytest,probabilities)),4),
            'confusion_matrix':confusion_matrix(ytest,pred).tolist()
        }
        joblib.dump(pipe,MODEL_FILES/(name+'.joblib'))
    result={'dataset':source,'samples':int(len(df)),'test_samples':int(len(ytest)),'test_failure_rate':round(float(ytest.mean()),4),'split':'random stratified 75/25, seed=42','features':FEATURES,'excluded_leakage':['UDI','Product ID','TWF','HDF','PWF','OSF','RNF'],'scores':reports,'note':'Demo and UCI results are not interchangeable. This is educational risk classification, not future failure-time prediction.'}
    (MODEL_FILES/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
def inference(name,values):
    if name not in models():raise ValueError('Unknown model')
    values={k:values[k] for k in FEATURES}
    frame=pd.DataFrame([values],columns=FEATURES)
    model=joblib.load(MODEL_FILES/(name+'.joblib'))
    score=float(model.predict_proba(frame)[0,1]);return score, int(score>=.5)
