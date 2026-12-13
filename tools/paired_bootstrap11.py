"""Resample complete test source groups for paired macro-F1 and Brier differences."""
import csv,json
from pathlib import Path
import numpy as np
v=Path(__file__).resolve().parents[1]/'reports/V11'
rows=list(csv.DictReader((v/'test_predictions.csv').open()))
groups=sorted({r['context_sha256'] for r in rows})
ids={k:i for i,k in enumerate(groups)}
stat=np.zeros((len(groups),2,6))
for r in rows:
 g=ids[r['context_sha256']];y=int(r['target'])
 for j,k in enumerate(['neural_risk','linear_risk']):
  p=float(r[k]);stat[g,j,2*y+int(p>=.5)]+=1;stat[g,j,4]+=(y-p)**2;stat[g,j,5]+=1
rng=np.random.default_rng(110);diff=[]
for _ in range(2000):
 s=stat[rng.integers(len(groups),size=len(groups))].sum(axis=0)
 tn,fp,fn,tp,ss,n=s.T
 f=tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn)
 diff.append([f[0]-f[1],ss[0]/n[0]-ss[1]/n[1]])
(v/'paired_intervals.json').write_text(json.dumps(dict(groups=len(groups),resamples=2000,mlp_minus_linear_macro_f1=np.quantile(np.array(diff)[:,0],[.025,.975]).tolist(),mlp_minus_linear_brier=np.quantile(np.array(diff)[:,1],[.025,.975]).tolist()),indent=2))
