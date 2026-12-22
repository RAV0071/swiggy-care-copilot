from pathlib import Path
import sys,time,json,pandas as pd
from fastapi.testclient import TestClient
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app import app
client=TestClient(app)
row=pd.read_csv(ROOT/'data/processed/orders_clean.csv').iloc[0].drop(labels=['refund_requested']).to_dict()
row['order_date']=pd.to_datetime(row['order_date']).strftime('%d-%m-%Y')
requests=[
 ('GET','/health',None),
 ('POST','/predict-risk',row),
 ('POST','/predict-risk',pd.read_csv(ROOT/'data/processed/orders_clean.csv').iloc[1].drop(labels=['refund_requested']).to_dict()),
 ('POST','/predict-risk',{'order_id':'bad'}),
 ('POST','/triage',{'ticket_text':'my order is very late'}),
 ('POST','/triage',{'ticket_text':'money debited but order not confirmed'}),
 ('POST','/triage',{'ticket_text':''}),
 ('POST','/ask',{'message':'How long does UPI refund take?','session_id':'api-demo'}),
 ('POST','/ask',{'message':'Can I use two promo codes?','session_id':'api-demo'}),
 ('POST','/ask',{'message':'','session_id':'api-demo'}),
]
rows=[]
for method,path,payload in requests:
 t=time.perf_counter();r=client.get(path) if method=='GET' else client.post(path,json=payload);elapsed=(time.perf_counter()-t)*1000
 rows.append({'method':method,'endpoint':path,'request':json.dumps(payload,default=str) if payload is not None else '{}','status':r.status_code,'response':json.dumps(r.json(),default=str),'elapsed_ms':round(elapsed,3)})
out=pd.DataFrame(rows);out.to_csv(ROOT/'data/processed/api_smoke_log.csv',index=False)
with open(ROOT/'docs/api_log.md','w') as f:
 f.write('# API request log and performance\n\nServer started in-process with FastAPI TestClient; these are real local HTTP requests and JSON responses.\n\n')
 for endpoint,g in out.groupby('endpoint',sort=False):
  f.write(f'## {endpoint}\n\n')
  f.write(g[['method','request','status','response','elapsed_ms']].to_markdown(index=False)+'\n\n')
 f.write('## Request timing summary\n\n'+out.groupby('endpoint').elapsed_ms.agg(['mean','max']).reset_index().to_markdown(index=False)+'\n\n')
 f.write('For reproducible live local service, run `uvicorn app:app --host 127.0.0.1 --port 8000`.\n')
print(out[['method','endpoint','status','elapsed_ms']].to_string(index=False))
