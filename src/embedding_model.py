"""MiniLM + PyTorch ticket classifier. Run: python -m src.embedding_model"""
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report,confusion_matrix
from src.data import ROOT,read_tickets
from src.text import clean_text
from src.rag import embed

def train():
    df=read_tickets(); texts=df.ticket_text.map(lambda x:clean_text(x,False,False)).tolist(); enc=LabelEncoder(); y=enc.fit_transform(df.category)
    X=embed(texts); assert X.shape[1]==384
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    torch.manual_seed(42); torch.set_num_threads(1); xt=torch.tensor(X[tr],dtype=torch.float32);yt=torch.tensor(y[tr],dtype=torch.long);loader=DataLoader(TensorDataset(xt,yt),batch_size=256,shuffle=True)
    model=nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.25),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,len(enc.classes_)))
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4);lossfn=nn.CrossEntropyLoss();rows=[]
    for epoch in range(1,101):
        model.train();losses=[]
        for xb,yb in loader:
            opt.zero_grad();loss=lossfn(model(xb),yb);loss.backward();opt.step();losses.append(float(loss.item()))
        if epoch%10==0:rows.append({'epoch':epoch,'loss':float(np.mean(losses))})
    model.eval()
    with torch.no_grad():pred=model(torch.tensor(X[te],dtype=torch.float32)).argmax(1).numpy()
    torch.save({'state_dict':model.state_dict(),'classes':enc.classes_.tolist(),'input_dim':384},ROOT/'models/ticket_mlp_v1.pt')
    rep=pd.DataFrame(classification_report(y[te],pred,target_names=enc.classes_,output_dict=True,zero_division=0)).T
    (ROOT/'docs/embedding_training.md').write_text('# MiniLM + PyTorch classifier training\n\n'+pd.DataFrame(rows).to_markdown(index=False)+'\n\n## Test metrics\n\n'+rep.to_markdown()+'\n\n## Confusion matrix\n\n'+pd.DataFrame(confusion_matrix(y[te],pred),index=enc.classes_,columns=enc.classes_).to_markdown()+'\n\nEmbedding source: `src.rag.embed`. It uses the public all-MiniLM-L6-v2 model when enabled and available; otherwise it uses a deterministic 384-dimensional offline hashing fallback. The actual source used is noted in the RAG report.\n\n## Training configuration\n\nInput vectors have 384 dimensions. The CPU network is Linear(384, 128) -> ReLU -> Dropout(0.25) -> Linear(128, 64) -> ReLU -> Linear(64, 6). It uses raw logits with CrossEntropyLoss, Adam at learning rate 0.001, batch size 256, 100 epochs and weight decay 0.0001; dropout and weight decay provide regularization. Evaluation uses model.eval() and torch.no_grad().\n')
    return rows,rep
if __name__=='__main__':train()
