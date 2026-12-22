from pathlib import Path
import re
from src.data import ROOT

def build_prompt(query,chunks,history=None):
    """Build a labelled, citation-aware prompt from policy, tool and memory context."""
    context='\n\n'.join(f"[{c.get('source') or c.get('policy_id') or 'MEMORY'}] {c['text']}" for c in chunks)
    examples='Example: “How long does UPI refund take?” -> UPI refunds take 2 to 3 business days [P02].\nExample: “Can I pay cash for a 3000 rupee order?” -> No. Cash on Delivery is limited to orders up to INR 2,000 [P06].'
    return f"Goal: Answer the customer using only the supplied context.\nContext: {context}\nConstraint: Cite policy IDs. If the context does not answer the question, say exactly: No policy found for this question. Keep the answer under 80 words.\nFormat: A concise, polite answer with citation.\nExamples: {examples}\nQuestion: {query}"
def mock_llm(prompt):
    """Deterministic extractive mock. Uses only the first retrieved policy chunk."""
    m=re.search(r'Question: (.*)$',prompt,re.S); q=m.group(1).lower() if m else ''
    context=prompt.split('Context:',1)[-1].split('Constraint:',1)[0]
    first_tag=re.match(r'\[(P\d{2}|MEMORY|TOOL)\]',context.strip())
    if first_tag and first_tag.group(1)=='MEMORY':
        try:
            import json
            memory=json.loads(context.strip().split('\n',1)[0].replace('[MEMORY] ',''))
        except Exception: memory={}
        facts=memory.get('key_facts',{}); recalled=memory.get('recalled_turns',[])
        if 'which order' in q or 'order i complained' in q: return f"You mentioned order {facts.get('last_order_id','not available')} earlier; your name is {facts.get('name','not available')}."
        if 'my name' in q: return f"You told me your name is {facts.get('name','not available')}."
        if recalled: 
            r=recalled[0]; return f"You asked earlier: ‘{r['text']}’ (recalled from turn {r['turn']}, similarity {r['score']:.3f})."
        return 'I could not find that detail in this conversation.'
    tool=re.search(r'\[TOOL\] (.*)',context)
    if tool:
        try:
            import ast
            payload=ast.literal_eval(tool.group(1))
        except Exception: payload={}
        if payload.get('error')=='order not found': return 'I could not find that order. Please check the order ID and try again.'
        if 'compensation_inr' in payload:
            amount=int(payload['compensation_inr']); delay=int(payload['delay_min'])
            if amount: return f'Your order was {delay} minutes late. The applicable wallet compensation is INR {amount} under P01. [P01]'
            return f'Your order was {delay} minutes late, below the 30-minute compensation threshold in P01. [P01]'
        if 'risk_probability' in payload: return f"Estimated refund-request risk: {payload['risk_probability']:.1%}; threshold {payload['threshold']:.2f}. This is a prioritization signal, not a refund decision."
        policy_words=['refund','upi','card','promo','coupon','cash','gold','cancel','mobile','number','app','policy']
        if 'order_id' in payload and not any(w in q for w in policy_words):
            delay=int(payload.get('delay_min',0)); amount=100 if delay>=60 else 50 if delay>=30 else 0
            return f"I found order {payload['order_id']}. It was {delay} minutes later than its promised ETA; applicable P01 wallet compensation is INR {amount}."
    first=re.search(r'\[(P\d{2})\]',context)
    if not first: return 'No policy found for this question.'
    chosen=first.group(1)
    relevance={
      'P01':['late','wait','delay','compensation','hour'], 'P02':['refund','upi','card','wallet','money','bank','back'],
      'P03':['missing','wrong item','raita','forgot'], 'P04':['cold','stale','food quality','hair','soggy','biryani'],
      'P05':['debited','deducted','payment','transaction'], 'P06':['cash','cod','3000','2000'],
      'P07':['cancel','cancellation','charge'], 'P08':['promo','coupon','codes'],
      'P09':['mobile','number','sim'], 'P10':['crash','freeze','app','cart'],
      'P11':['gold','delivery fee'], 'P12':['unresolved','escalat','three days','nobody solved']}
    if not any(w in q for w in relevance.get(chosen,[])): return 'No policy found for this question.'
    answers={'P01':'Orders 30 or more minutes late receive INR 50 wallet credit; 60 or more minutes late receive INR 100. [P01]','P02':'Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]','P03':'Report missing or incorrect items within 2 hours of delivery. A verified affected item may be refunded or replaced. [P03]','P04':'Raise cold, stale, spilled or unhygienic food complaints within 1 hour of delivery. Verified complaints receive a refund or replacement. [P04]','P05':'If payment is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]','P06':'No. Cash on Delivery is available only for orders up to INR 2,000. [P06]','P07':'Cancellation is free within 60 seconds. After restaurant acceptance, a cancellation fee may apply. [P07]','P08':'Only one promo code can be applied per order. [P08]','P09':'Change your registered number in account settings after OTP verification of the existing number. [P09]','P10':'Update the app and clear its cache. If the issue continues, contact support with device and app version. [P10]','P11':'Gold members receive free delivery on orders above INR 199 and priority care-ticket handling. [P11]','P12':'A ticket unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. [P12]'}
    return answers[chosen]

MIN_SCORE=0.15
def answer(query,k=3):
    from src.rag import retrieve
    chunks=retrieve(query,k)
    if not chunks or chunks[0]['score'] < MIN_SCORE: return 'No policy found for this question.',chunks,build_prompt(query,chunks)
    prompt=build_prompt(query,chunks); return mock_llm(prompt),chunks,prompt
