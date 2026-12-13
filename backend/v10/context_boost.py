"""Portable supervised gradient-boosted RAGTruth sentence screening; not web NLI."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .learned_relation import features,LABELS
WEIGHTS=Path(__file__).resolve().parents[2]/'models/v108_context_boost.npz'
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None

def probabilities(x,m):
    raw=np.array(m['base'],dtype=float).copy()
    for i in range(len(m['offsets'])-1):
        start=int(m['offsets'][i]);n=start
        while m['left'][n]>=0:
            n=start+int(m['left'][n] if x[int(m['feature'][n])]<=m['threshold'][n] else m['right'][n])
        raw[i%3]+=float(m['rate'][0])*m['values'][n]
    raw-=raw.max();p=np.exp(raw);p/=p.sum()
    z=m['cal_coef']@np.log(np.clip(p,1e-8,1))+m['cal_intercept'];z-=z.max();p=np.exp(z);return p/p.sum()

def predict(claim,context,language):
    m=load()
    if m is None or not bool(m['enabled'][0]) or language!='en' or not context.strip():return None
    p=probabilities(features(claim,context),m);result={LABELS[int(k)]:round(float(v),4) for k,v in zip(m['classes'],p)}
    return {'available':True,'prediction':max(result,key=result.get),'probabilities':result,'model':'V10.8 gradient-boosted context classifier','scope':'English RAGTruth annotated sentence screening only; not NLI or web-calibrated probability.'}
