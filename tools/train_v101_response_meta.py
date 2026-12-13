"""Fit context response model on train and learned ensemble on held-out validation; test untouched until final comparison."""
import csv,ast,json,hashlib,sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10.response_meta import context_features,WEIGHTS,logit
from tools.train_v10_ragtruth import features,metrics
rows=[]
with (ROOT/'data/RAGTruth.csv').open(encoding='utf8',newline='') as f:
    for x in csv.DictReader(f):
        if x['quality']!='good' or not x['output'].strip() or not x['context'].strip():continue
        try:lab=ast.literal_eval(x['hallucination_labels_processed'])
        except (SyntaxError,ValueError):continue
        group=hashlib.sha256(' '.join(x['context'].lower().split()).encode()).hexdigest();rows.append((context_features(x['output'],x['context']),features(x['query'],x['context'],x['output']),int(bool(lab.get('evident_conflict') or lab.get('baseless_info'))),group,x['task_type']))
X=np.stack([r[0] for r in rows]);y=np.array([r[2] for r in rows]);g=np.array([r[3] for r in rows]);ids=np.arange(len(rows));dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42).split(ids,y,g));tr,v=next(GroupShuffleSplit(n_splits=1,test_size=.17647,random_state=13).split(dev,y[dev],g[dev]));tr=dev[tr];v=dev[v];assert not(set(g[tr])&set(g[v]) or set(g[tr])&set(g[test]) or set(g[v])&set(g[test]))
sc=StandardScaler().fit(X[tr]);ctx=LogisticRegression(max_iter=400,class_weight='balanced').fit(sc.transform(X[tr]),y[tr]);ctxp=lambda i:ctx.predict_proba(sc.transform(X[i]))[:,1]
# Frozen original V10 model used only on held-out validation/test, same exact grouped split.
with np.load(ROOT/'models/v10_ragtruth_response_portable.npz',allow_pickle=False) as z:m={k:z[k] for k in z.files}
vect=HashingVectorizer(n_features=2**18,ngram_range=(1,2),alternate_sign=False,lowercase=True,norm='l2',token_pattern=r'(?u)\b\w+\b')
def base(i):
    X=vect.transform([rows[j][1] for j in i]);z=np.asarray(X.dot(m['coefficients'].ravel())).ravel()+m['intercept'][0];raw=1/(1+np.exp(-np.clip(z,-500,500)));z=m['calibrator_coef'][0,0]*logit(raw)+m['calibrator_intercept'][0];return 1/(1+np.exp(-np.clip(z,-500,500)))
bv=base(v);bt=base(test);V=np.c_[logit(bv),logit(ctxp(v))];T=np.c_[logit(bt),logit(ctxp(test))];meta=LogisticRegression(max_iter=300).fit(V,y[v]);pv=meta.predict_proba(V)[:,1];pt=meta.predict_proba(T)[:,1];thr=float(max(np.linspace(.1,.9,81),key=lambda t:f1_score(y[v],pv>=t,zero_division=0)))
np.savez_compressed(WEIGHTS,mean=sc.mean_,scale=sc.scale_,coef=ctx.coef_,intercept=ctx.intercept_,meta_coef=meta.coef_,meta_intercept=meta.intercept_,threshold=[thr]);report={'train':len(tr),'validation':len(v),'test':metrics(y[test],pt,thr),'base_same_test':metrics(y[test],bt,float(m['threshold'][0])),'validation':metrics(y[v],pv,thr),'threshold':thr,'method':'Context-feature logistic model trained on training groups; validation-fitted logistic ensemble with frozen V10 classifier; validation threshold; same grouped held-out test','limitations':'English RAGTruth only; validation used for fusion and threshold; no independent external test or semantic NLI.'};(ROOT/'models/v10_response_meta_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
