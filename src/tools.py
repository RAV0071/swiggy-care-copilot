import re, pandas as pd
from src.data import ROOT
from src.predict import predict_one,RISK_THRESHOLD
from src.rag import retrieve

def get_order_details(order_id):
    """Return verified fields for a six-digit synthetic order ID, or an error dictionary."""
    if not re.fullmatch(r'ORD\d{6}',str(order_id)): return {'error':'malformed order ID'}
    df=pd.read_csv(ROOT/'data/processed/orders_clean.csv'); row=df[df.order_id==order_id]
    if row.empty:return {'error':'order not found'}
    r=row.iloc[0]; delay=max(0,int(r.actual_delivery_min-r.promised_eta_min))
    return {'order_id':order_id,'city':r.city,'payment_mode':r.payment_mode,'order_value_inr':int(r.order_value_inr),'promised_eta_min':int(r.promised_eta_min),'actual_delivery_min':int(r.actual_delivery_min),'delay_min':delay,'membership_level':r.membership_level}
def check_delay_compensation(order_id):
    """Apply policy P01 and return delay minutes and the INR wallet credit."""
    d=get_order_details(order_id)
    if 'error' in d:return d
    delay=d['delay_min']; amount=100 if delay>=60 else 50 if delay>=30 else 0
    return {'order_id':order_id,'delay_min':delay,'compensation_inr':amount,'policy_id':'P01' if amount else None}
def predict_refund_risk(order_id):
    """Return the trained model's refund-request probability and threshold flag."""
    d=get_order_details(order_id)
    if 'error' in d:return d
    df=pd.read_csv(ROOT/'data/processed/orders_clean.csv'); row=df[df.order_id==order_id].iloc[0].to_dict()
    p=predict_one(row); return {'order_id':order_id,**p}
def search_policy(query):
    """Retrieve the three highest-scoring handbook chunks for a care-policy query."""
    return [{'chunk_id':x['chunk_id'],'policy_id':x.get('policy_id'),'text':x['text'],'score':x['score']} for x in retrieve(query,k=3)]
