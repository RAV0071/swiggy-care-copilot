from pathlib import Path
import sys,time,pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.predict import predict_one,predict_batch
from src.data import read_orders,clean_orders
raw=clean_orders(read_orders())
row=raw.iloc[0].drop(labels=['refund_requested']).to_dict();t=time.perf_counter()
for _ in range(100):predict_one(row)
single=time.perf_counter()-t
raw.drop(columns=['refund_requested']).to_csv(ROOT/'data/processed/benchmark_input.csv',index=False)
t=time.perf_counter();batch=predict_batch(ROOT/'data/processed/benchmark_input.csv',ROOT/'data/processed/benchmark_output.csv');batch_seconds=time.perf_counter()-t
sample=raw.head(20).drop(columns=['refund_requested']);sample.to_csv(ROOT/'data/processed/parity_input.csv',index=False)
parity_batch=predict_batch(ROOT/'data/processed/parity_input.csv',ROOT/'data/processed/parity_output.csv')
one=np.array([predict_one(r.to_dict())['risk_probability'] for _,r in sample.iterrows()]);diff=float(np.max(np.abs(one-parity_batch.risk_probability.to_numpy())))
results=pd.DataFrame([{'mode':'100 real-time calls','total_seconds':single,'per_order_ms':single*10},{'mode':'one 4,000-row batch','total_seconds':batch_seconds,'per_order_ms':batch_seconds/4000*1000}])
print(results.to_string(index=False));print('20-row max absolute probability difference:',diff)
report=ROOT/'docs/api_log.md';text=report.read_text() if report.exists() else '# API request log\n'
marker='## Batch versus real-time benchmark'
if marker in text:text=text.split(marker)[0].rstrip()+'\n\n'
text+=marker+'\n\nMeasured on this local CPU environment (100 single-record calls versus one 4,000-record batch):\n\n'+results.to_markdown(index=False)+'\n\nPrediction parity was checked in memory for 20 orders. Maximum absolute probability difference: `'+str(diff)+'` (required tolerance 1e-9).\n\nReal-time prediction is appropriate when a care ticket arrives and an individual order needs immediate prioritization. Batch scoring is appropriate for daily operations dashboards, proactive outreach lists, and workload planning across the full order table. A batch is more efficient for bulk scoring because it avoids repeated per-request setup overhead. Neither prediction mode makes refund eligibility decisions; care staff remain responsible for the outcome.\n'
report.write_text(text)
