"""Fit a binary response head with disjoint source-context groups and export NumPy weights."""
import ast,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,brier_score_loss,confusion_matrix,log_loss
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from backend.v10.response11 import features

def run():
    torch.manual_seed(110);torch.set_num_threads(2)
    rows=[]; seen=set()
    for r in csv.DictReader((root/'data/RAGTruth.csv').open(encoding='utf8')):
        a,c=r['output'],r['context']
        if r['quality']!='good' or not a.strip() or not c.strip():continue
        g=hashlib.sha256(' '.join(c.casefold().split()).encode()).hexdigest()
        key=(g,' '.join(a.casefold().split()))
        if key in seen:continue
        seen.add(key)
        labels=ast.literal_eval(r['hallucination_labels_processed'])
        rows.append((a,c,g,int(bool(labels['evident_conflict'] or labels['baseless_info'])),r['id']))
    x=torch.from_numpy(np.concatenate([features([r[0] for r in rows[i:i+128]],[r[1] for r in rows[i:i+128]]) for i in range(0,len(rows),128)]))
    y=np.array([r[3] for r in rows]); bucket=np.array([int(r[2][:8],16)%100 for r in rows])
    tr,va,ca,te=[np.where((bucket>=lo)&(bucket<hi))[0] for lo,hi in [(0,67),(67,78),(78,88),(88,100)]]
    net=nn.Sequential(nn.Linear(x.shape[1],96),nn.ReLU(),nn.Dropout(.2),nn.Linear(96,32),nn.ReLU(),nn.Linear(32,1))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    yy=torch.tensor(y,dtype=torch.float32); loss=nn.BCEWithLogitsLoss(); history=[];best=float('inf')
    for epoch in range(16):
        net.train()
        for idx in torch.tensor(tr)[torch.randperm(len(tr))].split(128):
            optimizer.zero_grad();value=loss(net(x[idx]).flatten(),yy[idx]);value.backward();optimizer.step()
        net.eval()
        with torch.no_grad(): val=float(loss(net(x[va]).flatten(),yy[va]))
        history.append(val)
        if val<best:
            best=val;best_epoch=epoch;state={k:v.detach().clone() for k,v in net.state_dict().items()}
        if epoch-best_epoch>=3:break
    net.load_state_dict(state)
    def logits(idx):return net(x[idx]).detach().numpy()
    calibrator=LogisticRegression().fit(logits(ca),y[ca])
    p=calibrator.predict_proba(logits(te))[:,1]
    baseline=LogisticRegression(max_iter=250).fit(x[tr].numpy(),y[tr])
    basecal=LogisticRegression().fit(baseline.decision_function(x[ca]).reshape(-1,1),y[ca])
    b=basecal.predict_proba(baseline.decision_function(x[te]).reshape(-1,1))[:,1]
    def metrics(p):
        z=y[te];a=p>=.5
        ece=sum(abs((p[m]-z[m]).mean())*m.mean() for i in range(10) if (m:=(np.minimum((p*10).astype(int),9)==i)).any())
        return dict(accuracy=accuracy_score(z,a),precision=precision_score(z,a),recall=recall_score(z,a),macro_f1=f1_score(z,a,average='macro'),auroc=roc_auc_score(z,p),auprc=average_precision_score(z,p),brier=brier_score_loss(z,p),ece=ece,matrix=confusion_matrix(z,a).tolist())
    out=root/'reports/V11';out.mkdir(exist_ok=True)
    stats=dict(counts=[len(i) for i in (tr,va,ca,te)],groups=[len({rows[j][2] for j in i}) for i in (tr,va,ca,te)],validation_loss=history,best_epoch=best_epoch+1,mlp=metrics(p),linear=metrics(b))
    (out/'training.json').write_text(json.dumps(stats,indent=2))
    with (out/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['row','context_sha256','target','neural_risk','linear_risk']);w.writerows((rows[j][4],rows[j][2],y[j],pp,bb) for j,pp,bb in zip(te,p,b))
    pack={}
    for i,layer in enumerate([net[0],net[3],net[5]],1):
        pack['w'+str(i)]=layer.weight.detach().numpy().T;pack['b'+str(i)]=layer.bias.detach().numpy()
    np.savez_compressed(root/'models/response11.npz',**pack,slope=calibrator.coef_,offset=calibrator.intercept_)
    print(stats)
if __name__=='__main__':run()
