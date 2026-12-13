"""Train new windowed MLP from real annotation offsets; no team-case tuning."""
import argparse,ast,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np, torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,log_loss,confusion_matrix
from scipy.optimize import minimize_scalar
from backend.v10 import window_neural as rt
from tools.train_v10_span import tokenize_sentence

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'notebook_training_outputs'/'window_neural');p.add_argument('--epochs',type=int,default=12);p.add_argument('--max-rows',type=int,default=6500);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(1801);torch.manual_seed(1801);torch.set_num_threads(2)
    with (ROOT/'data/RAGTruth.csv').open(encoding='utf8') as f:rows=[r for r in csv.DictReader(f) if r['quality']=='good' and r['context'].strip() and r['output'].strip()]
    rng.shuffle(rows);X=[];y=[];groups=[]
    for r in rows[:args.max_rows]:
        try:sp=json.loads(r['hallucination_labels'])
        except ValueError:continue
        c=r['context'];g=hashlib.sha256(' '.join(c.casefold().split()).encode()).hexdigest();seen=set()
        for s,b,e in tokenize_sentence(r['output']):
            spans=[v for v in sp if isinstance(v.get('start'),int) and isinstance(v.get('end'),int) and max(b,v['start'])<min(e,v['end'])];label=1 if any('conflict' in str(v.get('label_type','')).lower() for v in spans) else 2 if spans else 0
            if label in seen:continue
            seen.add(label);X.append(rt.features(s,c));y.append(label);groups.append(g)
    X=np.stack(X);y=np.asarray(y);g=np.asarray(groups);print('Samples',len(y), 'groups',len(set(g)),flush=True)
    def split(i,seed,frac):a,b=next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=seed).split(i,groups=g[i]));return i[a],i[b]
    dev,test=split(np.arange(len(y)),42,.15);train,val=split(dev,13,.18);valid,cal=split(val,79,.5)
    assert all(not set(g[a])&set(g[b]) for k,a in enumerate([train,valid,cal,test]) for b in [train,valid,cal,test][:k])
    mean=X[train].mean(0);scale=X[train].std(0).clip(.01);Z=(X-mean)/scale;T=torch.tensor(Z);Y=torch.tensor(y);net=nn.Sequential(nn.Linear(X.shape[1],192),nn.ReLU(),nn.Dropout(.25),nn.Linear(192,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.005);counts=np.bincount(y[train],minlength=3);weights=torch.tensor((len(train)/np.maximum(counts,1)/3)**.5,dtype=torch.float32);loss_fn=nn.CrossEntropyLoss(weight=weights);history=[];best=float('inf');state=None
    for ep in range(args.epochs):
        net.train();ls=[];perm=rng.permutation(train)
        for j in range(0,len(perm),128):
            ix=perm[j:j+128];loss=loss_fn(net(T[ix]),Y[ix]);opt.zero_grad();loss.backward();opt.step();ls.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():vl=float(nn.functional.cross_entropy(net(T[valid]),Y[valid]));history.append({'epoch':ep+1,'train_weighted_loss':float(np.mean(ls)),'validation_loss':vl})
        if vl<best:best=vl;state={k:v.detach().numpy().copy() for k,v in net.state_dict().items()};best_epoch=ep+1
        print(history[-1],flush=True)
        if ep+1-best_epoch>=3:break
    state.update(mean=mean,scale=scale)
    def probs(z,temp=1):z=z/temp;v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
    temperature=float(minimize_scalar(lambda t:log_loss(y[cal],probs(rt.logits(X[cal],state),t),labels=[0,1,2]),bounds=(.3,5),method='bounded').x)
    base=LogisticRegression(max_iter=300,class_weight='balanced').fit(Z[train],y[train])
    def metrics(i,p):
        labels=p.argmax(1);one=np.eye(3)[y[i]];conf=p.max(1);hit=(labels==y[i]);ece=sum(abs(hit[m].mean()-conf[m].mean())*m.mean() for low in np.arange(0,1,.1) if (m:=(conf>=low)&(conf<(low+.1000001))).any());return {'n':len(i),'macro_f1':float(f1_score(y[i],labels,average='macro',zero_division=0)),'log_loss':float(log_loss(y[i],p,labels=[0,1,2])),'multiclass_brier':float(np.mean(np.sum((p-one)**2,axis=1))),'ece':float(ece),'confusion_matrix':confusion_matrix(y[i],labels,labels=[0,1,2]).tolist()}
    rep={'scope':'English RAGTruth historical annotated sentence classification; sampled one sentence per label per response; exact context grouped, not fresh blind evaluation; no actual NLI/LLM traces. Research candidate only.','architecture':'544 features, Dense192/ReLU/Dropout -> Dense64/ReLU/Dropout -> 3 logits; actual dimension '+str(X.shape[1]),'split_counts':{k:{'n':len(i),'groups':len(set(g[i]))} for k,i in [('train',train),('validation',valid),('calibration',cal),('test',test)]},'history':history,'best_epoch':best_epoch,'temperature':temperature,'validation':{'neural':metrics(valid,probs(rt.logits(X[valid],state),temperature)),'logistic':metrics(valid,base.predict_proba(Z[valid]))},'test':{'neural':metrics(test,probs(rt.logits(X[test],state),temperature)),'logistic':metrics(test,base.predict_proba(Z[test]))},'enabled':False}
    state.update(temperature=[temperature],enabled=[False]);np.savez_compressed(args.out/'window_neural_v1018.npz',**state);(args.out/'window_neural_v1018_metrics.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
