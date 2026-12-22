from pathlib import Path
import pandas as pd, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
ROOT=Path(__file__).resolve().parents[1]
SEG_COLS=['orders_last_90d','avg_order_value_inr','customer_tenure_days']
def fit_segments(orders):
    c=orders.groupby('customer_id').agg({k:'first' for k in SEG_COLS}).reset_index()
    scaler=StandardScaler(); z=scaler.fit_transform(c[SEG_COLS]); rows=[]
    for k in range(2,7):
        km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(z)
        rows.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(z,km.labels_)})
    chosen=max(rows,key=lambda r:r['silhouette'])['k']
    model=KMeans(n_clusters=chosen,random_state=42,n_init=10).fit(z); c['segment']=model.labels_
    c.to_csv(ROOT/'data/processed/customer_segments.csv',index=False)
    joblib.dump({'scaler':scaler,'model':model,'columns':SEG_COLS,'n_clusters':chosen},ROOT/'models/segmenter.pkl')
    prof=c.groupby('segment').agg(customers=('customer_id','count'),orders_mean=('orders_last_90d','mean'),aov_mean=('avg_order_value_inr','mean'),tenure_mean=('customer_tenure_days','mean')).reset_index()
    def business_name(row):
        if row.orders_mean >= 10: return 'Frequent Loyalists'
        if row.aov_mean >= 600: return 'High-Value Regulars'
        if row.tenure_mean < 120: return 'New / Occasional Customers'
        return 'Steady Customers'
    prof['business_name']=prof.apply(business_name,axis=1)
    return c,prof,pd.DataFrame(rows),scaler,model
