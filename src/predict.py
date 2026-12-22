from pathlib import Path
import joblib, pandas as pd, numpy as np
from src.data import ROOT,read_orders,clean_orders
from src.features import build_features
RISK_THRESHOLD=.5
def load_model(version='v2'):
    """Load a versioned model bundle containing estimator, feature columns and threshold."""
    if version not in {'v1','v2'}: raise ValueError("version must be 'v1' or 'v2'")
    return joblib.load(ROOT/f'models/model_{version}.pkl')
def _matrix(df, bundle):
    
    seg_path=ROOT/'data/processed/customer_segments.csv'
    if seg_path.exists() and 'customer_id' in df.columns:
        seg=pd.read_csv(seg_path)[['customer_id','segment']]
        df=df.drop(columns=['segment'],errors='ignore').merge(seg,on='customer_id',how='left')
    f=build_features(df); X=f.drop(columns=['order_id','customer_id','order_date','city','membership_level','refund_requested'],errors='ignore').select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan)
    for c in bundle['columns']:
        if c not in X: X[c]=0
    return X[bundle['columns']]
def predict_one(order_dict,version='v2'):
    """Return risk probability and flag for one cleaned order record."""
    b=load_model(version); df=pd.DataFrame([order_dict]); df=clean_orders(df) if 'order_date' in df else df
    p=float(b['model'].predict_proba(_matrix(df,b))[:,1][0]); t=float(b.get('threshold',RISK_THRESHOLD))
    return {'risk_probability':p,'risk_flag':bool(p>=t),'threshold':t}
def predict_batch(input_csv,output_csv,version='v2'):
    """Score a CSV of orders and write probabilities and flags to an output CSV."""
    b=load_model(version); raw=pd.read_csv(input_csv); df=clean_orders(raw); probs=b['model'].predict_proba(_matrix(df,b))[:,1]
    out=raw.copy(); out['risk_probability']=probs; out['risk_flag']=probs>=float(b.get('threshold',RISK_THRESHOLD)); out.to_csv(output_csv,index=False); return out
