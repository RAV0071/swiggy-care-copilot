import pandas as pd

def build_features(df):
    """Create date, delivery, value, distance-band and encoded categorical features."""
    x=df.copy(); dt=pd.to_datetime(x['order_date'])
    x['order_month']=dt.dt.month
    x['order_dayofweek']=dt.dt.dayofweek
    x['is_weekend']=(dt.dt.dayofweek>=5).astype(int)
    x['delay_min']=(x.actual_delivery_min-x.promised_eta_min).clip(lower=0)
    x['delay_ratio']=x.delay_min/x.promised_eta_min.clip(lower=1)
    x['value_per_item']=x.order_value_inr/x.items_count.clip(lower=1)
    bins=[0,2,5,8,11,14.01]; labels=['Very short','Short','Medium','Long','Very long']
    x['distance_band']=pd.cut(x.delivery_distance_km,bins=bins,labels=labels,include_lowest=True).astype(str)
    mp={'Basic':0,'Silver':1,'Gold':2}; x['membership_level_code']=x.membership_level.map(mp).astype(int)
    cats=['city_tier','cuisine_category','payment_mode','weather']
    if 'segment' in x.columns: cats.append('segment')
    x=pd.get_dummies(x,columns=cats,prefix=cats,dtype=int)
    return x
