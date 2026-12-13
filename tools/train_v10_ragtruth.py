"""Train a reproducible group-held-out RAGTruth response-level supervised classifier.

NOT a universal truth detector and NOT an NLI or span model. No re-training at app launch.
Split by normalized *context* SHA256, not individual response rows. Model selection
and calibration/thresholds use validation only; test is untouched until the end.
"""
import ast, csv, hashlib, json, sys, time
from pathlib import Path
import joblib, numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score, brier_score_loss, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'RAGTruth.csv'; OUT=ROOT/'models'/'v10_ragtruth_response.joblib'; MET=ROOT/'models'/'v10_ragtruth_validation.json'

def features(q,context,a):
    # Exactly same representation at training and inference; do not silently translate.
    return f'[QUESTION] {str(q)[:1000]} [DOCUMENTS] {str(context)[:4500]} [ANSWER] {str(a)[:2500]}'

def metrics(y,p,t):
    label=(p>=t).astype(int)
    return {'n':int(len(y)),'positive':int(sum(y)),'precision':round(float(precision_score(y,label,zero_division=0)),4),
        'recall':round(float(recall_score(y,label,zero_division=0)),4),
        'f1':round(float(f1_score(y,label,zero_division=0)),4),
        'pr_auc':round(float(average_precision_score(y,p)),4),
        'roc_auc':round(float(roc_auc_score(y,p)),4) if len(set(y))==2 else None,
        'brier':round(float(brier_score_loss(y,p)),4),'confusion_tn_fp_fn_tp':confusion_matrix(y,label,labels=[0,1]).ravel().tolist()}

def main():
    started=time.monotonic(); rows=[];excluded=0
    with DATA.open(encoding='utf8',newline='') as file:
        for x in csv.DictReader(file):
            if x['quality']!='good' or not x['output'].strip() or not x['context'].strip():excluded+=1;continue
            try: lab=ast.literal_eval(x['hallucination_labels_processed'])
            except (SyntaxError,ValueError):excluded+=1;continue
            group=hashlib.sha256(' '.join(x['context'].lower().split()).encode()).hexdigest()
            rows.append((features(x['query'],x['context'],x['output']),int(bool(lab.get('evident_conflict') or lab.get('baseless_info'))),group,x['task_type']))
    x=[r[0] for r in rows]; y=np.array([r[1] for r in rows]); groups=np.array([r[2] for r in rows]); tasks=np.array([r[3] for r in rows]);
    ids=np.arange(len(rows)); split=GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42)
    dev,test=next(split.split(ids,y,groups)); split2=GroupShuffleSplit(n_splits=1,test_size=.17647,random_state=13)
    train_rel,val_rel=next(split2.split(dev,y[dev],groups[dev])); train=dev[train_rel];val=dev[val_rel]
    assert set(groups[train]).isdisjoint(groups[val]) and set(groups[val]).isdisjoint(groups[test]) and set(groups[train]).isdisjoint(groups[test])
    vectorizer=HashingVectorizer(n_features=2**18,ngram_range=(1,2),alternate_sign=False,lowercase=True,norm='l2',token_pattern=r'(?u)\b\w+\b')
    tr=vectorizer.transform([x[i] for i in train]); va=vectorizer.transform([x[i] for i in val]); te=vectorizer.transform([x[i] for i in test])
    clf=SGDClassifier(loss='log_loss',alpha=1e-5,max_iter=65,tol=2e-4,random_state=42,average=True,class_weight='balanced')
    clf.fit(tr,y[train]); raw_v=clf.predict_proba(va)[:,1]
    # Calibrate on validation. Threshold chosen on same set may be optimistic: report untouched test.
    eps=1e-5;logit=lambda p: np.log(np.clip(p,eps,1-eps)/(1-np.clip(p,eps,1-eps)))
    cal=LogisticRegression(max_iter=200,random_state=42).fit(logit(raw_v).reshape(-1,1),y[val]); p_v=cal.predict_proba(logit(raw_v).reshape(-1,1))[:,1]
    grid=np.linspace(.10,.90,81); threshold=float(max(grid,key=lambda t:f1_score(y[val],p_v>=t,zero_division=0)))
    raw_t=clf.predict_proba(te)[:,1]; p_t=cal.predict_proba(logit(raw_t).reshape(-1,1))[:,1]
    by_task={}
    for task in sorted(set(tasks[test])):
        mask=tasks[test]==task
        if sum(mask)>2:by_task[task]=metrics(y[test][mask],p_t[mask],threshold)
    info={'dataset':'RAGTruth.csv (local bundled; author: RAGTruth)','label':'evident_conflict OR baseless_info','method':'HashingVectorizer + trained SGDClassifier + validation Platt calibration',
          'split':'context-hash grouped 70/15/15 approx; test untouched until model/threshold frozen',
          'split_counts':{'train':len(train),'validation':len(val),'test':len(test),'excluded':excluded},
          'threshold':threshold,'validation':metrics(y[val],p_v,threshold),'test':metrics(y[test],p_t,threshold),'test_by_task':by_task,
          'group_overlap':0,'trained_seconds':round(time.monotonic()-started,2),
          'caveat':'Dataset-domain probability only; no guarantee for multilingual, agent logs, adversarial or new domains. Never treat source-free output as verified.'}
    OUT.parent.mkdir(exist_ok=True)
    joblib.dump({'classifier':clf,'calibrator':cal,'vectorizer_settings':'hash2-18-word1-2','threshold':threshold,'metadata':info},OUT,compress=3)
    # portable inference avoids unpickling a model created with a different scikit-learn version
    np.savez_compressed(OUT.with_name('v10_ragtruth_response_portable.npz'),
        coefficients=clf.coef_.astype('float32'), intercept=clf.intercept_.astype('float64'),
        calibrator_coef=cal.coef_.astype('float64'),calibrator_intercept=cal.intercept_.astype('float64'),
        threshold=np.array([threshold]), feature_size=np.array([2**18]))
    MET.write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False,indent=2));print('SAVED',OUT)
if __name__=='__main__': main()
