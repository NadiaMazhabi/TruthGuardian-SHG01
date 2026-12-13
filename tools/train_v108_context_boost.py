"""Same natural-label RAGTruth split/features as V10.1; learned non-linear replacement."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report,log_loss,f1_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10.learned_relation import features,load,LABELS
from backend.v10.context_boost import WEIGHTS,probabilities
from tools.train_v10_span import tokenize_sentence
X=[];y=[];groups=[]
with (ROOT/'data/RAGTruth.csv').open(encoding='utf8',newline='') as f:
    for i,row in enumerate(csv.DictReader(f)):
        if row['quality']!='good' or not row['context']:continue
        spans=json.loads(row['hallucination_labels']);g=hashlib.sha256(' '.join(row['context'].casefold().split()).encode()).hexdigest();seen=set()
        for s,a,b in tokenize_sentence(row['output']):
            overlap=[v for v in spans if isinstance(v.get('start'),int) and isinstance(v.get('end'),int) and max(a,v['start'])<min(b,v['end'])];label=1 if any('conflict' in str(v.get('label_type','')).lower() for v in overlap) else 2 if overlap else 0
            if label in seen:continue
            seen.add(label);X.append(features(s,row['context']));y.append(label);groups.append(g)
        if i and i%4000==0:print('Feature extraction',i,flush=True)
X=np.asarray(X);y=np.asarray(y);g=np.asarray(groups);idx=np.arange(len(y));dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42).split(idx,y,g));tr,v=next(GroupShuffleSplit(n_splits=1,test_size=.17647,random_state=13).split(dev,y[dev],g[dev]));tr=dev[tr];v=dev[v]
assert not(set(g[tr])&set(g[v]) or set(g[tr])&set(g[test]) or set(g[v])&set(g[test]))
print('Train/val/test',len(tr),len(v),len(test),flush=True)
m=GradientBoostingClassifier(n_estimators=70,max_depth=3,learning_rate=.07,random_state=42,min_samples_leaf=15).fit(X[tr],y[tr]);raw=lambda i:np.log(np.clip(m.predict_proba(X[i]),1e-8,1));cal=LogisticRegression(max_iter=400).fit(raw(v),y[v]);p=lambda i:cal.predict_proba(raw(i));old=load()
def old_p(i):
    z=((X[i]-old['mean'])/old['scale'])@old['coef'].T+old['intercept'];z-=z.max(axis=1,keepdims=True);q=np.exp(z);q/=q.sum(axis=1,keepdims=True);z=np.log(np.clip(q,1e-8,1))@old['cal_coef'].T+old['cal_intercept'];z-=z.max(axis=1,keepdims=True);q=np.exp(z);return q/q.sum(axis=1,keepdims=True)
def metrics(i,pr):return {'macro_f1':float(f1_score(y[i],pr.argmax(1),average='macro')),'log_loss':float(log_loss(y[i],pr)),'report':classification_report(y[i],pr.argmax(1),target_names=LABELS,output_dict=True,zero_division=0)}
val_new=metrics(v,p(v));val_old=metrics(v,old_p(v));enabled=val_new['macro_f1']>val_old['macro_f1'] and val_new['log_loss']<=val_old['log_loss']
arrays={k:[] for k in ['left','right','feature','threshold','values']};offsets=[0]
for est in m.estimators_.ravel():
    t=est.tree_;arrays['left'].extend(t.children_left);arrays['right'].extend(t.children_right);arrays['feature'].extend(t.feature);arrays['threshold'].extend(t.threshold);arrays['values'].extend(t.value.ravel());offsets.append(len(arrays['left']))
pack={**{k:np.asarray(vv) for k,vv in arrays.items()},'offsets':np.array(offsets),'rate':np.array([m.learning_rate]),'base':np.log(m.init_.class_prior_),'cal_coef':cal.coef_,'cal_intercept':cal.intercept_,'classes':cal.classes_,'enabled':np.array([enabled])}
assert np.max(np.abs(np.stack([probabilities(X[j],pack) for j in v[:100]])-p(v)[:100]))<1e-5
np.savez_compressed(WEIGHTS,**pack)
report={'train':len(tr),'validation':len(v),'test':len(test),'enabled_by_validation':bool(enabled),'validation_old':val_old,'validation_new':val_new,'test_old':metrics(test,old_p(test)),'test_new':metrics(test,p(test)),'limitations':'Same RAGTruth English selected sentence labels, exact context-hash grouped splits; no web, token-span or general NLI calibration. Validation selects deployment; test not used for fitting or selection. Previous reports already examined; not a new external benchmark.'}
(ROOT/'models/v108_context_boost_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:{'macro_f1':z['macro_f1'],'log_loss':z['log_loss']} if isinstance(z,dict) and 'macro_f1' in z else z for k,z in report.items()},indent=2),flush=True)
