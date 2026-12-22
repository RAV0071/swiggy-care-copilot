from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def read_orders(path=None): return pd.read_csv(path or ROOT/'data/raw/orders.csv')
def read_tickets(path=None): return pd.read_csv(path or ROOT/'data/raw/tickets.csv')
def audit_orders(df):
    return {"shape":df.shape,"dtypes":df.dtypes.astype(str).to_dict(),"missing":df.isna().sum().to_dict(),"duplicate_rows":int(df.duplicated().sum()),"describe":df.select_dtypes('number').describe().round(3)}
def clean_orders(df):
    x=df.drop_duplicates(keep='first').copy()
    parsed=pd.to_datetime(x.order_date,format='%d-%m-%Y',errors='coerce')
    already_parsed=parsed.isna()
    if already_parsed.any(): parsed.loc[already_parsed]=pd.to_datetime(x.loc[already_parsed,'order_date'],errors='coerce')
    x['order_date']=parsed
    raw_path=ROOT/'data/raw/orders.csv'
    if raw_path.exists():
        reference=pd.read_csv(raw_path).drop_duplicates()
        rating_median=reference.restaurant_rating.median(); age_median=reference.customer_age.median()
        q1,q3=reference.order_value_inr.quantile([.25,.75]); iqr=q3-q1; threshold=q3+1.5*iqr
    else:
        rating_median=x.restaurant_rating.median(); age_median=x.customer_age.median(); q1,q3=x.order_value_inr.quantile([.25,.75]); iqr=q3-q1; threshold=q3+1.5*iqr
    x['restaurant_rating']=x.restaurant_rating.fillna(rating_median)
    x['customer_age']=x.customer_age.fillna(age_median)
    x['is_high_value_order']=(x.order_value_inr > threshold).astype(int)
    return x.reset_index(drop=True)
