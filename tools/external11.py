"""Frozen cross-corpus evaluation of two screening heads on bundled RAGBench test samples."""
import ast,csv,sys,time,json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score,brier_score_loss,roc_auc_score,average_precision_score,accuracy_score
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from backend.v10 import response11,truthnet
from backend.v10.windowed import relevant_context
csv.field_size_limit(32000000)
out=root/'reports/V11';rows=[]
for path in sorted((root/'data/ragbench_samples').glob('*_test.csv')):
    for r in csv.DictReader(path.open(encoding='utf8')):
        y=r['adherence_score'].strip().lower()
        if y not in ('true','false'):continue
        docs=ast.literal_eval(r['documents'])
        context='\n'.join(docs);q,a=r['question'],r['response']
        scores=[]
        for method in ('previous_response_head','v11'):
            start=time.perf_counter()
            score=truthnet.response(q,a,relevant_context(a,context,limit=12000),'en') if method.startswith('previous') else response11.predict(a,context,'en','supplied_documents')
            scores.extend([score['probability'],time.perf_counter()-start])
        rows.append([path.stem,r['id'],int(y=='false'),*scores])
with (out/'external.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['dataset','id','target','truthnet_risk','truthnet_s','mlp_risk','mlp_s']);w.writerows(rows)
y=np.array([r[2] for r in rows]);result={}
for name,i in [('10.24 TruthNet response',3),('V11 MLP',5)]:
    p=np.array([r[i] for r in rows]);result[name]=dict(n=len(y),positive=int(y.sum()),accuracy=accuracy_score(y,p>=.5),macro_f1=f1_score(y,p>=.5,average='macro'),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=brier_score_loss(y,p),median_ms=float(np.median([r[i+1] for r in rows])*1000))
(out/'external_metrics.json').write_text(json.dumps(result,indent=2))
