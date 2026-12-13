"""Train RAGTruth sentence-overlap hallucination screening model (not span NLI).

Uses RAGTruth native start/end hallucination annotations. For each original
answer sentence, supervision = any overlap with a true annotated hallucinated span.
Reports a held-out context-grouped sentence-level F1; does NOT claim token F1,
NLI or globally calibrated risk. No training at application startup.
"""
from __future__ import annotations
import json,csv,hashlib,ast,re,time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier,LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_score,recall_score,f1_score,average_precision_score,roc_auc_score,brier_score_loss
ROOT=Path(__file__).resolve().parents[1]
FILE=ROOT/'data'/'RAGTruth.csv';OUT=ROOT/'models'/'v10_span_screen_portable.npz';MET=ROOT/'models'/'v10_span_screen_metrics.json'

def tokenize_sentence(text):
    for m in re.finditer(r'[^.!?؟\n]+(?:[.!?؟]+|$)',text):
        a,b=m.span();sentence=m.group().strip();begin=a+len(m.group())-len(m.group().lstrip());
        if len(sentence)>=8:yield (sentence,begin,begin+len(sentence))

def feature_text(question,context,claim):
    return f'[QUESTION] {str(question)[:400]} [EVIDENCE] {str(context)[:850]} [CLAIM] {str(claim)[:400]}'

def safe_spans(s):
    try:sp=json.loads(s)
    except (TypeError,ValueError):return []
    result=[]
    for x in sp if isinstance(sp,list) else []:
        if not isinstance(x,dict):continue
        start=x.get('start');end=x.get('end')
        if isinstance(start,int) and isinstance(end,int) and end>start:
            result.append((start,end))
    return result

def score(y,p,t):
    pred=(p>=t).astype(int)
    return {'samples':len(y),'positives':int(sum(y)),'precision':round(float(precision_score(y,pred,zero_division=0)),4),
    'recall':round(float(recall_score(y,pred,zero_division=0)),4),
    'f1':round(float(f1_score(y,pred,zero_division=0)),4),
    'pr_auc':round(float(average_precision_score(y,p)),4),
    'roc_auc':round(float(roc_auc_score(y,p)),4) if len(set(y))==2 else None,
    'brier':round(float(brier_score_loss(y,p)),4)}

def main():
    begin=time.monotonic();rows=[]
    with FILE.open(encoding='utf8',newline='') as f:
        for item in csv.DictReader(f):
            if item['quality']!='good':continue
            spans=safe_spans(item['hallucination_labels']); answer=item['output'];context=item['context'];q=item['query']
            group=hashlib.sha256(' '.join(context.lower().split()).encode()).hexdigest()
            positives=[];negatives=[]
            for claim,s,e in tokenize_sentence(answer):
                label=int(any(max(s,p)<min(e,q) for p,q in spans))
                (positives if label else negatives).append((feature_text(q,context,claim),label,group,item['task_type']))
            # Deterministic bounded sampling keeps CPU training practical on Windows.
            rows.extend(positives[:1]);rows.extend(negatives[:1])
    x=[r[0] for r in rows];y=np.array([r[1] for r in rows]);groups=np.array([r[2] for r in rows]);tasks=np.array([r[3] for r in rows]);ids=np.arange(len(rows))
    split=GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42);dev,test=next(split.split(ids,y,groups));
    split2=GroupShuffleSplit(n_splits=1,test_size=.17647,random_state=13);trrel,vr=next(split2.split(dev,y[dev],groups[dev]));train=dev[trrel];val=dev[vr]
    assert set(groups[train]).isdisjoint(groups[val]) and set(groups[val]).isdisjoint(groups[test]) and set(groups[train]).isdisjoint(groups[test])
    vec=HashingVectorizer(n_features=2**17,ngram_range=(1,2),alternate_sign=False,lowercase=True,token_pattern=r'(?u)\b\w+\b')
    X=vec.transform([x[i] for i in train]);V=vec.transform([x[i] for i in val]);T=vec.transform([x[i] for i in test]);
    clf=SGDClassifier(loss='log_loss',alpha=1.2e-5,max_iter=25,tol=1e-3,random_state=42,class_weight='balanced',average=True)
    clf.fit(X,y[train]);rv=clf.predict_proba(V)[:,1]
    eps=1e-5;lg=lambda p:np.log(np.clip(p,eps,1-eps)/(1-np.clip(p,eps,1-eps)))
    cal=LogisticRegression(max_iter=200).fit(lg(rv).reshape(-1,1),y[val]);pv=cal.predict_proba(lg(rv).reshape(-1,1))[:,1]
    grid=np.arange(.15,.851,.025);threshold=float(max(grid,key=lambda t:f1_score(y[val],pv>=t,zero_division=0)))
    rt=clf.predict_proba(T)[:,1];pt=cal.predict_proba(lg(rt).reshape(-1,1))[:,1]
    results={'method':'RAGTruth hallucinated-offset-overlap supervision; claim sentence-level only',
        'split':'train/validation/test grouped by context SHA256; no context overlap','threshold':threshold,
        'counts':{'train':len(train),'validation':len(val),'test':len(test)},
        'validation':score(y[val],pv,threshold),'test':score(y[test],pt,threshold),'test_by_task':{},
        'limitations':'Sentence label = any annotated hallucination offset overlap. Not a token span model or NLI. English benchmark domain only.',
        'sampling':'At most one annotated-positive and one annotated-negative sentence per response; test reflects this selection, not natural prevalence', 'seconds':round(time.monotonic()-begin,2)}
    for task in sorted(set(tasks[test])):
        mask=tasks[test]==task;results['test_by_task'][task]=score(y[test][mask],pt[mask],threshold)
    np.savez_compressed(OUT,coefficients=clf.coef_.astype('float32'),intercept=clf.intercept_.astype('float64'),
        calibrator_coef=cal.coef_.astype('float64'),calibrator_intercept=cal.intercept_.astype('float64'),
        threshold=np.array([threshold]),feature_size=np.array([2**17]))
    MET.write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(results,ensure_ascii=False,indent=2));print('SAVED',OUT)
if __name__=='__main__':main()
