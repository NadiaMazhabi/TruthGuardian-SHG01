"""Train two supervised RAGTruth error-type screeners: conflict and baseless info.
Does NOT classify numerical/date/citation-specific types without labels.
"""
import ast,csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier,LogisticRegression
from sklearn.metrics import f1_score,precision_score,recall_score,average_precision_score,roc_auc_score
from train_v10_ragtruth import features
ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'data/RAGTruth.csv';OUT=ROOT/'models/v10_error_types_portable.npz';MET=ROOT/'models/v10_error_types_metrics.json'

def main():
    t=time.monotonic();rows=[]
    with IN.open(encoding='utf8',newline='') as f:
        for item in csv.DictReader(f):
            if item['quality']!='good' or not item['context'].strip():continue
            try:lab=ast.literal_eval(item['hallucination_labels_processed'])
            except (SyntaxError,ValueError):continue
            group=hashlib.sha256(' '.join(item['context'].lower().split()).encode()).hexdigest()
            rows.append((features(item['query'],item['context'],item['output']),group,int(bool(lab.get('evident_conflict'))),int(bool(lab.get('baseless_info')))))
    y=np.array([[r[2],r[3]] for r in rows]);groups=np.array([r[1] for r in rows]);idx=np.arange(len(rows))
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42).split(idx,y,groups));tr_rel,vrel=next(GroupShuffleSplit(n_splits=1,test_size=.17647,random_state=13).split(dev,y[dev],groups[dev]));tr=dev[tr_rel];val=dev[vrel]
    vec=HashingVectorizer(n_features=2**18,ngram_range=(1,2),alternate_sign=False,lowercase=True,token_pattern=r'(?u)\b\w+\b')
    X=vec.transform([rows[i][0] for i in tr]);V=vec.transform([rows[i][0] for i in val]);T=vec.transform([rows[i][0] for i in test]);
    result={'split':'grouped by reference context; held-out test after threshold/calibration selection','labels':{},'elapsed_seconds':None}
    pack={}
    for col,name in enumerate(['EVIDENT_CONFLICT','BASELESS_INFORMATION']):
        clf=SGDClassifier(loss='log_loss',alpha=1e-5,max_iter=65,tol=2e-4,random_state=42,average=True,class_weight='balanced')
        clf.fit(X,y[tr,col]);raw=clf.predict_proba(V)[:,1]
        def logits(p):p=np.clip(p,1e-5,1-1e-5);return np.log(p/(1-p))
        cal=LogisticRegression(max_iter=200).fit(logits(raw).reshape(-1,1),y[val,col]);pv=cal.predict_proba(logits(raw).reshape(-1,1))[:,1]
        threshold=max(np.linspace(.10,.9,81),key=lambda x:f1_score(y[val,col],pv>=x,zero_division=0))
        pt=cal.predict_proba(logits(clf.predict_proba(T)[:,1]).reshape(-1,1))[:,1]
        pred=pt>=threshold
        result['labels'][name]={'threshold':round(float(threshold),4),'test_n':len(test),
            'test_positive':int(sum(y[test,col])),'test_precision':round(float(precision_score(y[test,col],pred,zero_division=0)),4),
            'test_recall':round(float(recall_score(y[test,col],pred,zero_division=0)),4),
            'test_f1':round(float(f1_score(y[test,col],pred,zero_division=0)),4),
            'test_pr_auc':round(float(average_precision_score(y[test,col],pt)),4)}
        pack[name+'_coeff']=clf.coef_.astype('float32');pack[name+'_intercept']=clf.intercept_.astype('float64')
        pack[name+'_calcoef']=cal.coef_.astype('float64');pack[name+'_calintercept']=cal.intercept_.astype('float64')
        pack[name+'_threshold']=np.array([threshold])
    np.savez_compressed(OUT,**pack,feature_size=np.array([2**18]))
    result['elapsed_seconds']=round(time.monotonic()-t,2)
    result['limitation']='Two RAGTruth response-level error categories ONLY, English benchmark distribution. Not exact hallucinatory span label or calibrated medical/legal risk.'
    MET.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
