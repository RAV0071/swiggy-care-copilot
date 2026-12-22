from collections import deque
from src.rag import embed,cosine_sim
class Memory:
    def __init__(self,max_context_tokens=150): self.buffer=[]; self.key_facts={}; self.vectors=[]; self.max_context_tokens=max_context_tokens
    def add(self,role,text):
        self.buffer.append({'role':role,'text':text})
        if role=='user':
            import re
            m=re.search(r'\bORD\d{6}\b',text); 
            if m:self.key_facts['last_order_id']=m.group(0)
            n=re.search(r"(?:my name is|i am) ([A-Za-z]+)",text,re.I)
            if n:self.key_facts['name']=n.group(1)
            c=re.search(r'from ([A-Za-z ]+)',text,re.I)
            if c:self.key_facts['city']=c.group(1).strip()
        if role=='user': self.vectors.append({'turn':sum(1 for x in self.buffer if x['role']=='user')-1,'text':text,'vector':embed([text])[0].tolist()})
    def recall(self,query,k=2,exclude_latest=False):
        if not self.vectors:return []
        items=self.vectors[:-1] if exclude_latest else self.vectors
        q=embed([query])[0]; scored=[(cosine_sim(q,v['vector']),v) for v in items]
        return [{'score':s,**v} for s,v in sorted(scored,key=lambda x:x[0],reverse=True)[:k]]
    def history_for_prompt(self):
        selected=[]; used=0
        for turn in reversed(self.buffer):
            cost=len(turn['text'].split())
            if used+cost>self.max_context_tokens: break
            selected.append(turn); used+=cost
        return list(reversed(selected)),used
