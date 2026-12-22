import sys
from pathlib import Path
import numpy as np,pandas as pd,pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.text import clean_text
from src.rag import section_chunks,cosine_sim
from src.llm import mock_llm,build_prompt
from src.data import read_orders,clean_orders

def test_clean_text_removes_noise():
    s=clean_text('HELP @abc #urgent order #ORD000123 https://x.com!!! 123')
    assert '@' not in s and '#' not in s and 'https' not in s and 'ord000123' not in s

def test_policy_chunk_count():
    p=(Path(__file__).resolve().parents[1]/'data/raw/policies.md').read_text()
    assert len(section_chunks(p))==12

def test_mock_llm_cites_policy():
    c=[{'policy_id':'P02','text':'UPI refunds take 2 to 3 business days.'}]
    assert '[P02]' in mock_llm(build_prompt('How long does UPI refund take?',c))

def test_cosine(): assert abs(cosine_sim([1,0],[1,0])-1)<1e-9

def test_cleaning_acceptance():
    x=clean_orders(read_orders())
    assert len(x)==4000 and x.order_id.is_unique and not x.isna().any().any()

def test_single_and_batch_predictions_match():
    root=Path(__file__).resolve().parents[1]
    if not (root/'models/refund_model.pkl').exists(): pytest.skip('Run python run_project.py first')
    from src.predict import predict_one,predict_batch
    df=clean_orders(read_orders()).head(20).drop(columns=['refund_requested'])
    source=root/'data/processed/test_batch.csv'; dest=root/'data/processed/test_batch_predictions.csv'
    df.to_csv(source,index=False); batch=predict_batch(source,dest)
    one=np.array([predict_one(row.to_dict())['risk_probability'] for _,row in df.iterrows()])
    assert np.max(np.abs(one-batch.risk_probability.to_numpy()))<1e-9

def test_ticket_router_expected_category():
    from src.text import classify_ticket
    category,confidence=classify_ticket('my order has not arrived and it is late')
    assert category=='late_delivery' and 0.0 <= confidence <= 1.0

def test_agent_remembers_order_and_name():
    from src.agent import run_agent
    from src.memory import Memory
    session=Memory()
    run_agent('Hi, I am Aarav from Pune.',session)
    run_agent('My order ORD000266 was very late.',session)
    answer=run_agent('Remind me which order I complained about and what is my name?',session)['answer']
    assert 'ORD000266' in answer and 'Aarav' in answer

def test_both_model_versions_load():
    root=Path(__file__).resolve().parents[1]
    if not (root/'models/model_v1.pkl').exists() or not (root/'models/model_v2.pkl').exists(): pytest.skip('Run python run_project.py first')
    from src.predict import load_model
    assert load_model('v1')['model'] is not None
    assert load_model('v2')['model'] is not None

def test_feature_engineering_contract():
    from src.features import build_features
    x=clean_orders(read_orders())
    f=build_features(x)
    required={'order_month','order_dayofweek','is_weekend','delay_min','delay_ratio','value_per_item','distance_band','membership_level_code','customer_id','order_id','refund_requested'}
    assert required.issubset(set(f.columns))
    assert f.distance_band.notna().all()
    assert set(f.membership_level_code.unique()).issubset({0,1,2})
