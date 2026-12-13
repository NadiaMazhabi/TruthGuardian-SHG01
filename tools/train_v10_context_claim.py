"""Fit supervised claim/context screen on RAGTruth. No startup training."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report,log_loss,balanced_accuracy_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10.learned_relation import features,WEIGHTS,LABELS
from tools.train_v10_span import tokenize_sentence
X=[];y=[];groups=[]
with (ROOT/'data/RAGTruth.csv').open(encoding='utf8',newline='') as f:
    for row in csv.DictReader(f):
        if row['quality']!='good' or not row['context']:continue
        spans=json.loads(row['hallucination_labels']);g=hashlib.sha256(' '.join(row['context'].casefold().split()).encode()).hexdigest();seen=set()
        for s,a,b in tokenize_sentence(row['output']):
            overlap=[v for v in spans if isinstance(v.get('start'),int) and isinstance(v.get('end'),int) and max(a,v['start'])<min(b,v['end'])];label=1 if any('conflict' in str(v.get('label_type','')).lower() for v in overlap) else 2 if overlap else 0
            if label in seen:continue
            seen.add(label);X.append(features(s,row['context']));y.append(label);groups.append(g)
X=np.asarray(X);y=np.asarray(y);g=np.asarray(groups);idx=np.arange(len(y));dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42).split(idx,y,g));tr,v=next(GroupShuffleSplit(n_splits=1,test_size=.17647,random_state=13).split(dev,y[dev],g[dev]));tr=dev[tr];v=dev[v]
assert not(set(g[tr])&set(g[v]) or set(g[tr])&set(g[test]) or set(g[v])&set(g[test]))
sc=StandardScaler().fit(X[tr]);clf=LogisticRegression(max_iter=400,class_weight='balanced').fit(sc.transform(X[tr]),y[tr]);raw=lambda i:np.log(np.clip(clf.predict_proba(sc.transform(X[i])),1e-8,1));cal=LogisticRegression(max_iter=400).fit(raw(v),y[v]);p=cal.predict_proba(raw(test));pred=cal.classes_[p.argmax(1)]
np.savez_compressed(WEIGHTS,mean=sc.mean_,scale=sc.scale_,coef=clf.coef_,intercept=clf.intercept_,cal_coef=cal.coef_,cal_intercept=cal.intercept_,classes=cal.classes_)
report={'train':len(tr),'validation':len(v),'test':len(test),'labels':LABELS,'test_report':classification_report(y[test],pred,target_names=LABELS,output_dict=True,zero_division=0),'log_loss':log_loss(y[test],p),'balanced_accuracy':balanced_accuracy_score(y[test],pred),'limitations':'English RAGTruth selected sentence-overlap labels; at most one per category per answer; conflict precedence. Context hash grouped. Not semantic entailment or web/cross-language calibration.'};(ROOT/'models/v10_context_claim_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
