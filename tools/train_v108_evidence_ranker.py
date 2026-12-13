"""Train a supervised sentence evidence ranker on bundled RAGBench sample labels.
Exact document overlap across splits is removed; validation chooses whether to deploy.
Labels were provided by RAGBench annotating models, not new human judgments.
"""
import ast,csv,glob,hashlib,json,sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10.evidence_ranker import features,WEIGHTS
csv.field_size_limit(100_000_000)
def digest(s):return hashlib.sha256(' '.join(s.casefold().split()).encode()).hexdigest()
seen=set();sets={};counts={}
for split in ('train','validation','test'):
    groups=[];new=set();skipped=0;rows=0
    for f in sorted((ROOT/'data/ragbench_samples').glob('*_'+split+'.csv')):
        for r in csv.DictReader(f.open(encoding='utf8')):
            try:
                docs=ast.literal_eval(r['documents_sentences']);claims=dict(ast.literal_eval(r['response_sentences']));labels=ast.literal_eval(r['sentence_support_information'])
                docs_hash={digest(' '.join(t for _,t in doc)) for doc in docs};qhash=digest(r['question'])
                if (docs_hash|{qhash})&seen:skipped+=1;continue
                new.update(docs_hash|{qhash});rows+=1
                passages={k:t for doc in docs for k,t in doc}
                for item in labels:
                    claim=claims.get(item.get('response_sentence_key'));positive=set(item.get('supporting_sentence_keys') or [])&passages.keys()
                    if not claim or not positive:continue
                    X=np.stack([features(claim,r['question'],v) for v in passages.values()]);y=np.array([k in positive for k in passages],int)
                    groups.append((X,y))
            except (ValueError,TypeError,SyntaxError,KeyError):continue
    seen.update(new);sets[split]=groups;counts[split]={'records':rows,'overlapping_records_excluded':skipped,'claim_groups':len(groups),'candidate_pairs':sum(len(y) for _,y in groups)}
assert all(sets.values()),counts
X=np.concatenate([x for x,y in sets['train']]);y=np.concatenate([y for x,y in sets['train']]);sc=StandardScaler().fit(X);m=LogisticRegression(max_iter=300,class_weight='balanced',random_state=42).fit(sc.transform(X),y)
def evaluate(groups,learned):
    hit=[];rec=[];mrr=[]
    for x,y in groups:
        s=m.decision_function(sc.transform(x)) if learned else x[:,0]+x[:,1]+x[:,4]+x[:,5]
        ranked=y[np.argsort(-s,kind='stable')];hit.append(bool(ranked[:5].sum()));rec.append(float(ranked[:5].sum()/max(1,y.sum())));mrr.append(1/(np.flatnonzero(ranked)[0]+1))
    return {'hit_at_5':float(np.mean(hit)),'recall_at_5':float(np.mean(rec)),'mrr':float(np.mean(mrr))}
validation={k:evaluate(sets['validation'],k=='learned') for k in ('lexical','learned')}
enabled=validation['learned']['mrr']>validation['lexical']['mrr'] and validation['learned']['recall_at_5']>=validation['lexical']['recall_at_5']
np.savez_compressed(WEIGHTS,mean=sc.mean_,scale=sc.scale_,coef=m.coef_,intercept=m.intercept_,enabled=[enabled])
report={'dataset':'Bundled RAGBench sample CSV files (covidqa, cuad, delucionqa)','split_counts':counts,'validation':validation,'test':{k:evaluate(sets['test'],k=='learned') for k in ('lexical','learned')},'enabled_by_validation':bool(enabled),'limits':'Small sample, RAGBench model-annotated supporting sentence keys, not human truth/NLI. Exact document/question overlap exclusion; paraphrase overlap not assessed. Comparison is lexical overlap baseline, not V9 end-to-end or full BM25. No probability of hallucination.'}
(ROOT/'models/v108_evidence_ranker_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
