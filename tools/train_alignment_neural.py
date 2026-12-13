"""Fit an English claim diagnostic; V10.18 document-group partitions remain frozen."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.v10 import alignment_neural as rt, window_neural as old
from tools.train_v10_span import tokenize_sentence

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def collect():
    rng = np.random.default_rng(1801)
    with (ROOT/'data/RAGTruth.csv').open(encoding='utf-8', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['quality']=='good' and r['context'].strip() and r['output'].strip()]
    rng.shuffle(rows)
    examples, groups, tasks = [], [], []
    for i, row in enumerate(rows):
        if i == 3500:
            legacy_n = len(examples)
        context = row['context']
        group = digest(' '.join(context.casefold().split()))
        spans = json.loads(row['hallucination_labels'])
        seen = set()
        for sentence, start, end in tokenize_sentence(row['output']):
            overlaps = [s for s in spans if max(start,s['start']) < min(end,s['end'])]
            label = 1 if any('conflict' in s['label_type'].lower() for s in overlaps) else 2 if overlaps else 0
            if label not in seen:
                examples.append((sentence,context,label))
                groups.append(group)
                tasks.append(row['task_type'])
                seen.add(label)
    g = np.asarray(groups)
    def split(ix, seed, frac):
        a,b = next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=seed).split(ix,groups=g[ix]))
        return ix[a], ix[b]
    dev,test = split(np.arange(legacy_n),42,.15)
    train,held = split(dev,13,.18)
    val,cal = split(held,79,.5)
    forbidden = set(g[np.r_[val,cal,test]])
    extra = [i for i in range(legacy_n,len(g)) if g[i] not in forbidden]
    train = np.r_[train,extra]
    parts = dict(train=train,validation=val,calibration=cal,test=test)
    for name, ix in parts.items():
        assert all(not set(g[ix]) & set(g[j]) for n,j in parts.items() if n != name)
    y = np.array([s[2] for s in examples])
    chosen = np.concatenate(list(parts.values()))
    X = {}
    groups_by_context = defaultdict(list)
    for i in chosen:
        sentence, ctx, _ = examples[i]
        groups_by_context[rt.relevant_context(sentence, ctx, limit=12000)].append(i)
    for ctx, indices in groups_by_context.items():
        prepared = rt.EvidenceWindow(ctx)
        for i in indices:
            X[i] = prepared.features(examples[i][0])
    return np.stack([X[i] for i in chosen]), y[chosen], g[chosen], np.array(tasks)[chosen], parts

def metrics(y, p):
    predicted = p.argmax(1)
    conf = p.max(1)
    bins = np.minimum((conf*10).astype(int),9)
    ece = sum(np.abs((predicted[m]==y[m]).mean()-conf[m].mean())*m.mean() for b in range(10) if (m:=bins==b).any())
    return dict(n=len(y),macro_f1=float(f1_score(y,predicted,labels=[0,1,2],average='macro',zero_division=0)),
                confusion_matrix=confusion_matrix(y,predicted,labels=[0,1,2]).tolist(),
                log_loss=float(log_loss(y,p,labels=[0,1,2])),ece=float(ece),
                multiclass_brier=float(np.square(p-np.eye(3)[y]).sum(1).mean()))

def train(args):
    import torch
    from torch import nn
    torch.manual_seed(1919)
    torch.set_num_threads(2)
    rng = np.random.default_rng(1919)
    X,y,g,tasks,parts = collect()
    slices={}; counts={}; start=0
    for name,ix in parts.items():
        slices[name]=s=slice(start,start+len(ix)); start += len(ix)
        counts[name]={'samples':len(ix),'groups':len(set(g[s])),'group_digest':digest('\n'.join(sorted(set(g[s]))))}
    print('Partitions',counts,flush=True)
    t,v,c,te = (slices[n] for n in ('train','validation','calibration','test'))
    mean,scale = X[t].mean(0), X[t].std(0).clip(.01)
    Z=torch.from_numpy((X-mean)/scale); Y=torch.from_numpy(y)
    net=nn.Sequential(nn.Linear(X.shape[1],112),nn.ReLU(),nn.Dropout(.25),nn.Linear(112,40),nn.ReLU(),nn.Dropout(.2),nn.Linear(40,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.005)
    weights=(len(y[t])/(3*np.bincount(y[t])))**.5
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    best=-1; history=[]; state={}
    for epoch in range(1,31):
        net.train()
        for ix in np.array_split(rng.permutation(t.stop),max(1,t.stop//128)):
            loss=criterion(net(Z[ix]),Y[ix]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.inference_mode(): pred=net(Z[v]).argmax(1).numpy()
        score=float(f1_score(y[v],pred,average='macro'))
        history.append({'epoch':epoch,'validation_macro_f1':score})
        if score>best:
            best=score; best_epoch=epoch
            state={'mean':mean,'scale':scale}
            for i,layer in enumerate((net[0],net[3],net[6])):
                state[f'w{i}']=layer.weight.detach().numpy().copy()
                state[f'b{i}']=layer.bias.detach().numpy().copy()
        if epoch-best_epoch>=5:break
    z=rt.logits(X,state)
    temp=float(minimize_scalar(lambda a: log_loss(y[c],softmax(z[c]/a,axis=1),labels=[0,1,2]),bounds=(.3,5),method='bounded').x)
    state['temperature']=np.array([temp],np.float32)
    previous=old.load()
    old_p=softmax(old.logits(X[:,:544],previous)/previous['temperature'].item(),axis=1)
    p=softmax(z/temp,axis=1)
    report={'scope':'English historical RAGTruth. First sentence per label per response. Exact normalized-context groups. New training groups only outside held validation, calibration and test. Old and new tests identical.',
            'labels':['supported screen','conflict screen','unsupported screen'],'architecture':[X.shape[1],112,40,3],
            'seed':1919,'splits':counts,'best_epoch':best_epoch,'selection':'validation macro F1; patience 5; test used only for evaluation',
            'temperature':temp,'history':history,
            'validation':{'v1018':metrics(y[v],old_p[v]),'v1019':metrics(y[v],p[v])},
            'test':{'v1018':metrics(y[te],old_p[te]),'v1019':metrics(y[te],p[te])},
            'test_by_task':{str(task):metrics(y[te][tasks[te]==task],p[te][tasks[te]==task]) for task in np.unique(tasks[te])}}
    # Paired allocation by context, so multiple sentences from one document stay together.
    yy=y[te]; groups=g[te]; unit=[np.flatnonzero(groups==key) for key in sorted(set(groups))]
    new=p[te].argmax(1); old_labels=old_p[te].argmax(1); differences=[]
    for _ in range(1000):
        ix=np.concatenate([unit[i] for i in rng.integers(len(unit),size=len(unit))])
        def f1(vals):return f1_score(yy[ix],vals[ix],labels=[0,1,2],average='macro',zero_division=0)
        differences.append(f1(new)-f1(old_labels))
    report['paired_context_bootstrap_delta_macro_f1_95pct']=np.quantile(differences,[.025,.975]).tolist()
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/'alignment_neural_v1019.npz',**state)
    (args.out/'alignment_neural_v1019_metrics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('validation','test','paired_context_bootstrap_delta_macro_f1_95pct')},indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'notebook_training_outputs/alignment')
    train(parser.parse_args())
