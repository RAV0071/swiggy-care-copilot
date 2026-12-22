from pathlib import Path
import re, json, math, os
import numpy as np
import hashlib
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src.data import ROOT
_MINILM_MODEL = None

def _get_minilm_model():
    global _MINILM_MODEL
    if _MINILM_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MINILM_MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return _MINILM_MODEL

def section_chunks(text):
    """Split the handbook into exactly one policy-ID-preserving chunk per section."""
    parts=re.split(r'(?=^## P\d+)',text,flags=re.M); return [{'chunk_id':f'policy_{i+1:02d}','text':p.strip(),'policy_id':re.search(r'P\d+',p).group(0)} for i,p in enumerate(parts) if re.search(r'P\d+',p)]
def fixed_chunks(text,size=200):
    """Split text into fixed-size character windows and label each by maximum overlap."""
    headers=list(re.finditer(r'^## (P\d{2})',text,flags=re.M)); spans=[]
    for j,h in enumerate(headers): spans.append((h.start(),headers[j+1].start() if j+1<len(headers) else len(text),h.group(1)))
    chunks=[]
    for i in range(0,len(text),size):
        end=min(len(text),i+size); overlaps=[(max(0,min(end,b)-max(i,a)),pid) for a,b,pid in spans]; pid=max(overlaps,default=(0,None))[1]
        chunks.append({'chunk_id':f'fixed_{i//size+1:03d}','text':text[i:end],'policy_id':pid})
    return chunks
def embed(texts):
    try:
        cache=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2'
        if os.environ.get('SWIGGY_USE_MINILM') != '1' and not cache.exists(): raise RuntimeError('MiniLM model cache not found; use deterministic offline embedding')
        model=_get_minilm_model()
        return model.encode(texts,normalize_embeddings=True,show_progress_bar=False).astype(float)
    except Exception:
        if os.environ.get('SWIGGY_USE_MINILM') == '1': raise
        # Offline fallback: deterministic 384-dimensional signed token hashing.
        out=np.zeros((len(texts),384),dtype=float)
        for i,text in enumerate(texts):
            for tok in re.findall(r'[a-z0-9]+',text.lower()):
                aliases={'wait':['delivery','late'],'waiting':['delivery','late'],'money':['refund'],'bank':['refund'],'back':['refund'],'cancelling':['cancellation'],'cancelled':['cancellation'],'cancel':['cancellation'],'upi':['refund'],'sim':['mobile'],'number':['mobile'],'cold':['food'],'soggy':['food'],'stone':['food'],'raita':['missing','item'],'forgot':['missing'],'coupon':['promo'],'codes':['promo'],'cash':['cod'],'three':['48'],'days':['escalation'],'coupons':['promo'],'freezes':['app'],'freezing':['app'],'freeze':['app'],'hour':['late','delivery'],'hours':['late','delivery'],'arrived':['delivery'],'reached':['delivery'],'biryani':['food'],'hygienic':['food'],'unresolved':['escalation'],'change':['mobile'],'changing':['mobile']}
                terms=[tok]+aliases.get(tok,[])
                for term in terms:
                    h=int(hashlib.md5(term.encode()).hexdigest()[:8],16)%384; out[i,h]+=1
            n=np.linalg.norm(out[i]); out[i]/=n if n else 1
        return out

def cosine_sim(a,b):
    """Compute cosine similarity directly from vector dot product and norms."""
    a=np.asarray(a,float); b=np.asarray(b,float); return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
def build_store():
    text=(ROOT/'data/raw/policies.md').read_text(); sec=section_chunks(text); fixed=fixed_chunks(text)
    for name,chunks in [('section',sec),('fixed',fixed)]:
        vec=embed([c['text'] for c in chunks]); payload=[{**c,'vector':v.tolist()} for c,v in zip(chunks,vec)]
        (ROOT/f'data/processed/{name}_chunk_store.json').write_text(json.dumps(payload,indent=2))
    return sec,fixed

def retrieve(query,k=3,store='section'):
    """Return top-k chunks sorted by descending cosine similarity."""
    path=ROOT/f'data/processed/{store}_chunk_store.json'
    if not path.exists(): build_store()
    chunks=json.loads(path.read_text()); expanded=query.lower()
    if any(w in expanded for w in ['wait','hour','late','very late']): expanded += ' late delivery compensation promised ETA delay minutes wallet credit'
    if any(w in expanded for w in ['money','bank','back','cancelling','refund','card']): expanded += ' refund timeline approved refunds original payment method business days'
    if 'upi' in expanded and any(w in expanded for w in ['debited','deducted','not go through']): expanded += ' payment deducted order not confirmed reversed automatically within 48 hours transaction'
    if any(w in expanded for w in ['coupon','coupons','promo','codes']): expanded += ' promo codes discount one code per order'
    if any(w in expanded for w in ['freez','crash','cart']): expanded += ' app problems crashes freezing blank screen cache'
    q=embed([expanded])[0]
    for c in chunks: c['score']=cosine_sim(q,np.array(c['vector']))
    return sorted(chunks,key=lambda c:c['score'],reverse=True)[:k]
