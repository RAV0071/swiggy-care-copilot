import re,json
from pathlib import Path
from src.text import classify_ticket
from src.memory import Memory
from src.tools import get_order_details,check_delay_compensation,predict_refund_risk,search_policy
from src.llm import build_prompt,mock_llm,MIN_SCORE
from src.data import ROOT

def run_agent(message,session):
    """Run the perceive-reason-act-observe loop with local tools and session memory."""
    trace=[]
    def log(thought,action,action_input,observation): trace.append({'thought':thought,'action':action,'action_input':action_input,'observation':observation})
    if not str(message).strip(): return {'answer':'Please enter a message so I can help.','trace':trace}
    mem=session if isinstance(session,Memory) else Memory(); mem.add('user',message)
    order_match=re.search(r'ORD\d{6}',message,re.I); order_id=order_match.group(0).upper() if order_match else None
    if re.search(r'ORD\d{5,}',message,re.I) and not order_match: return {'answer':'Please share a valid order ID in the format ORD followed by six digits.','trace':trace}
    q=message.lower()
    history,buffer_tokens=mem.history_for_prompt()
    recalled=mem.recall(message,k=2,exclude_latest=True)
    memory_payload={'key_facts':mem.key_facts,'buffer_view':history,'buffer_tokens':buffer_tokens,'recalled_turns':[{'turn':r['turn']+1,'text':r['text'],'score':r['score']} for r in recalled]}
    memory_chunk={'source':'MEMORY','text':json.dumps(memory_payload)}
    if any(x in q for x in ['remind me','what did i ask earlier','which order','what is my name','my name']):
        answer=mock_llm(build_prompt(message,[memory_chunk]));mem.add('assistant',answer);return {'answer':answer,'trace':trace,'memory_recall':recalled[:1]}
    if q.strip() in {'hi','hello','hey','good morning','good afternoon'} or q.startswith('hi, i am '):
        answer='Hello! I am here to help with your order or care-policy questions. What can I help you with?';mem.add('assistant',answer);return {'answer':answer,'trace':trace}
    if not order_id and any(x in q for x in ['late','delay','compensation','wait']): order_id=mem.key_facts.get('last_order_id')
    if order_id and not re.fullmatch(r'ORD\d{6}',order_id): return {'answer':'Please share a valid order ID.','trace':trace}
    category,confidence=classify_ticket(message);thought=f'Ticket category is {category} (confidence {confidence:.3f}); validate identifiers and select tools by documented routing rules.';results=[]
    if order_id:
        d=get_order_details(order_id);log(thought,'get_order_details',{'order_id':order_id},d);results.append(d)
        if 'error' in d:
            prompt=build_prompt(message,[{'source':'TOOL','text':str(d)}]);answer=mock_llm(prompt);mem.add('assistant',answer);return {'answer':answer,'trace':trace,'category':category}
        if any(w in q for w in ['late','delay','compensation','wait']):
            c=check_delay_compensation(order_id);log(thought,'check_delay_compensation',{'order_id':order_id},c);results.append(c)
            policy=(ROOT/'data/raw/policies.md').read_text(); p01=policy.split('## P01',1)[1].split('## P02',1)[0]
            chunks=[{'policy_id':'P01','text':'## P01'+p01},{'source':'TOOL','text':str(c)},memory_chunk]
            answer=mock_llm(build_prompt(message,chunks));mem.add('assistant',answer);return {'answer':answer,'trace':trace,'category':category,'confidence':confidence}
        if any(w in q for w in ['refund risk','risk probability']):
            r=predict_refund_risk(order_id);log(thought,'predict_refund_risk',{'order_id':order_id},r);answer=mock_llm(build_prompt(message,[{'source':'TOOL','text':str(r)},memory_chunk]));mem.add('assistant',answer);return {'answer':answer,'trace':trace,'category':category}
        policy_intent=any(w in q for w in ['policy','refund','upi','card','promo','coupon','cash','gold','cancel','mobile','number','app','how long','delivery fee','unresolved','escalat'])
        if policy_intent:
            pol=search_policy(message);log(thought,'search_policy',{'query':message},pol)
            chunks=[{'text':x['text'],'policy_id':x.get('policy_id')} for x in pol if x['score']>=MIN_SCORE]+[{'source':'TOOL','text':str(d)},memory_chunk]
            answer=mock_llm(build_prompt(message,chunks))
        else: answer=mock_llm(build_prompt(message,[{'source':'TOOL','text':str(d)},memory_chunk]))
        mem.add('assistant',answer);return {'answer':answer,'trace':trace,'category':category}
    policy_intent=any(w in q for w in ['policy','refund','upi','card','promo','coupon','cash','gold','cancel','mobile','number','app','how long','compensation','delivery fee','unresolved','escalat'])
    if policy_intent or not results:
        pol=search_policy(message);log(thought,'search_policy',{'query':message},pol)
        if pol and pol[0]['score'] < MIN_SCORE: pol=[]
        results.append(pol)
    chunks=[]
    for result in results:
        if isinstance(result,list):chunks.extend([{'text':x['text'],'policy_id':x.get('policy_id')} for x in result])
    chunks.append(memory_chunk)
    answer=mock_llm(build_prompt(message,chunks)) if chunks else ('No policy found for this question.' if policy_intent else 'I can help with your order or care policy. Please share a valid order ID or ask a specific policy question.')
    mem.add('assistant',answer);return {'answer':answer,'trace':trace,'category':category,'confidence':confidence}
