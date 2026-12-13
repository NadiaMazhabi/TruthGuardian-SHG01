"""Experimental response fusion using frozen train-only raw scores and grouped validation.
Never fit on the test. Deploy only if validation improves over existing ensemble.
"""
import csv,ast,json,hashlib,sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score,brier_score_loss
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10.context_boost import load as load_boost
from backend.v10.response_meta import context_features,load as load_meta,logit
from backend.v10.learned_relation import features as rel_features
from backend.v10.spans import sentence_spans
from tools.train_v10_ragtruth import features,metrics
from backend.v10.response_fusion import combine_features,boost_batch,WEIGHTS
rows=[]
for x in csv.DictReader((ROOT/'data/RAGTruth.csv').open(encoding='utf8')):
    if x['quality']!='good' or not x['output'].strip() or not x['context'].strip():continue
    try:lab=ast.literal_eval(x['hallucination_labels_processed'])
    except (SyntaxError,ValueError):continue
    g=hashlib.sha256(' '.join(x['context'].lower().split()).encode()).hexdigest();rows.append((x['query'],x['context'],x['output'],int(bool(lab.get('evident_conflict') or lab.get('baseless_info'))),g))
y=np.array([r[3] for r in rows]);g=np.array([r[4] for r in rows]);ids=np.arange(len(rows));dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42).split(ids,y,g));tr,v=next(GroupShuffleSplit(n_splits=1,test_size=.17647,random_state=13).split(dev,y[dev],g[dev]));v=dev[v];tr=dev[tr]
fit,threshold=next(GroupShuffleSplit(n_splits=1,test_size=.45,random_state=108).split(v,y[v],g[v]));fit=v[fit];threshold=v[threshold];assert not(set(g[fit])&set(g[threshold]) or set(g[v])&set(g[test]) or set(g[tr])&set(g[test]))
with np.load(ROOT/'models/v10_ragtruth_response_portable.npz',allow_pickle=False) as z:base={k:z[k] for k in z.files}
meta=load_meta();bm=load_boost();ix=np.r_[fit,threshold,test];vec=HashingVectorizer(n_features=2**18,ngram_range=(1,2),alternate_sign=False,lowercase=True,norm='l2',token_pattern=r'(?u)\b\w+\b');X=vec.transform([features(*rows[j][:3]) for j in ix]);raw=np.asarray(X.dot(base['coefficients'].ravel())).ravel()+base['intercept'][0];sig=lambda z:1/(1+np.exp(-np.clip(z,-500,500)));basep=sig(base['calibrator_coef'][0,0]*logit(sig(raw))+base['calibrator_intercept'][0]);
new=[];old=[]
for k,j in enumerate(ix):
    q,context,a,_,_=rows[j];cf=context_features(a,context);cx=sig(float(meta['coef'].ravel()@((cf-meta['mean'])/meta['scale'])+meta['intercept'][0]));old.append(float(sig(meta['meta_coef'].ravel()@np.array([logit(basep[k]),logit(cx)])+meta['meta_intercept'][0])));new.append(combine_features(a,context,float(raw[k]),bm))
    if k and k%1000==0:print('Fusion features',k,flush=True)
new=np.stack(new);old=np.array(old);yy=y[ix];n=len(fit);m=len(threshold);clf=LogisticRegression(max_iter=400,random_state=108).fit(new[:n],yy[:n]);p=clf.predict_proba(new)[:,1];grid=np.linspace(.1,.9,81);t=float(max(grid,key=lambda x:f1_score(yy[n:n+m],p[n:n+m]>=x,zero_division=0)));val_old=metrics(yy[n:n+m],old[n:n+m],float(meta['threshold'][0]));val_new=metrics(yy[n:n+m],p[n:n+m],t);enabled=val_new['f1']>val_old['f1'] and val_new['brier']<=val_old['brier'];np.savez_compressed(WEIGHTS,coef=clf.coef_,intercept=clf.intercept_,threshold=[t],enabled=[enabled]);report={'fusion_fit':n,'threshold_validation':m,'test':len(test),'enabled_by_validation':bool(enabled),'validation_old':val_old,'validation_new':val_new,'test_old':metrics(yy[n+m:],old[n+m:],float(meta['threshold'][0])),'test_new':metrics(yy[n+m:],p[n+m:],t),'limits':'English RAGTruth only; frozen raw base and raw boosted sentence model trained on disjoint train groups; grouped validation fusion/threshold; same historical test. Not NLI or web-calibrated probability.'};(ROOT/'models/v108_response_fusion_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
