import re, string, math
from collections import Counter
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from sklearn.pipeline import Pipeline
from pathlib import Path
from src.data import ROOT,read_tickets
URL=re.compile(r'https?://\S+|www\.\S+',re.I); MENTION=re.compile(r'@\w+'); ORDER=re.compile(r'\border\s*#?\s*ORD\d+\b',re.I)
def clean_text(text,stop_words=True,stem=True):
    """Normalize a ticket, remove identifiers/noise, optionally remove stopwords and stem."""
    s=str(text).lower(); s=URL.sub(' ',s); s=MENTION.sub(' ',s); s=re.sub(r'#[a-z0-9_]+',' ',s); s=ORDER.sub(' ',s); s=re.sub(r'\bord\d+\b',' ',s); s=s.translate(str.maketrans('','',string.punctuation+string.digits)); s=re.sub(r'\s+',' ',s).strip()
    tokens=s.split()
    if stop_words: tokens=[w for w in tokens if w not in ENGLISH_STOP_WORDS]
    if stem:
        from nltk.stem import PorterStemmer
        stemmer=PorterStemmer(); tokens=[stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)
def tfidf_manual(doc_index,term):
    docs=[clean_text(t,True).split() for t in read_tickets().ticket_text]; n=len(docs); tf=docs[doc_index].count(term)/max(1,len(docs[doc_index])); df=sum(term in set(d) for d in docs); idf=math.log(n/max(1,df)); return tf,idf,tf*idf
def train_text():
    df=read_tickets(); df['clean']=df.ticket_text.map(clean_text); df['light']=df.ticket_text.map(lambda x:clean_text(x,False,False))
    xtr,xte,ytr,yte=train_test_split(df.clean,df.category,test_size=.2,random_state=42,stratify=df.category)
    pipe=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True)),('clf',LogisticRegression(max_iter=2000,C=8))]).fit(xtr,ytr)
    pred=pipe.predict(xte); report=classification_report(yte,pred,output_dict=True,zero_division=0); joblib_path=ROOT/'models/ticket_tfidf_v1.pkl'
    import joblib; joblib.dump(pipe,joblib_path)
    return df,pipe,report,confusion_matrix(yte,pred,labels=sorted(df.category.unique())),yte,pred

def classify_ticket(text):
    import joblib
    model=joblib.load(ROOT/'models/ticket_tfidf_v1.pkl'); probs=model.predict_proba([clean_text(text)])[0]; i=int(np.argmax(probs)); return str(model.classes_[i]),float(probs[i])
