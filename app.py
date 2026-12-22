from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from typing import Optional
import pandas as pd, time
from src.data import ROOT,clean_orders,read_orders
from src.features import build_features
from src.predict import predict_one,RISK_THRESHOLD,load_model
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory
app=FastAPI(title='Swiggy Care Copilot API',version='1.0.0')
sessions={}
class OrderInput(BaseModel):
    order_id:str; customer_id:str; order_date:str; order_hour:int; city:str; city_tier:str; cuisine_category:str; membership_level:str; payment_mode:str; weather:str; items_count:int; order_value_inr:float; delivery_distance_km:float; promised_eta_min:int; actual_delivery_min:int; restaurant_rating:float; customer_age:float; customer_tenure_days:int; orders_last_90d:int; avg_order_value_inr:float
class TicketInput(BaseModel): ticket_text:str=Field(min_length=1)
class AskInput(BaseModel): message:str=Field(min_length=1); session_id:str=Field(min_length=1)
@app.get('/health')
def health():
    try: version='v2' if (ROOT/'models/model_v2.pkl').exists() else 'unavailable'
    except Exception: version='unavailable'
    return {'status':'ok','model_version':version}
@app.post('/predict-risk')
def predict_risk(payload:OrderInput):
    try:return {'order_id':payload.order_id,**predict_one(payload.model_dump())}
    except Exception as e: raise HTTPException(422,str(e))
@app.post('/triage')
def triage(payload:TicketInput):
    try:
        cat,conf=classify_ticket(payload.ticket_text); return {'category':cat,'confidence':conf}
    except Exception as e: raise HTTPException(503,str(e))
@app.post('/ask')
def ask(payload:AskInput):
    session=sessions.setdefault(payload.session_id,Memory())
    try:return run_agent(payload.message,session)
    except Exception as e: raise HTTPException(422,str(e))
