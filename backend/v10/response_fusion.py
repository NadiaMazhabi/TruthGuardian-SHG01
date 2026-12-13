"""Experimental response risk learned from frozen response & context model scores."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from .context_boost import load as load_boost
from .learned_relation import features
from .spans import sentence_spans
WEIGHTS=Path(__file__).resolve().parents[2]/'models/v108_response_fusion.npz'
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None

def boost_batch(x,m):
    raw=np.tile(m['base'],(len(x),1))
    for i in range(len(m['offsets'])-1):
        start=int(m['offsets'][i]);n=np.full(len(x),start,dtype=int)
        while True:
            active=np.flatnonzero(m['left'][n]>=0)
            if not len(active):break
            nodes=n[active];n[active]=start+np.where(x[active,m['feature'][nodes]]<=m['threshold'][nodes],m['left'][nodes],m['right'][nodes])
        raw[:,i%3]+=float(m['rate'][0])*m['values'][n]
    raw-=raw.max(axis=1,keepdims=True);p=np.exp(raw);return p/p.sum(axis=1,keepdims=True)

def combine_features(answer,context,base_logit,m):
    fs=np.stack([features(c['text'],context) for c in sentence_spans(answer,30)] or [features(answer,context)]);pr=boost_batch(fs,m)
    return np.r_[np.clip(base_logit,-20,20),pr.mean(0),pr.max(0),pr.min(0),np.log1p(len(pr))]

def predict(answer,context,base_logit):
    m=load();b=load_boost()
    if m is None or b is None or not bool(m['enabled'][0]) or base_logit is None:return None
    z=float(m['coef'].ravel()@combine_features(answer,context,base_logit,b)+m['intercept'][0]);p=float(1/(1+np.exp(-np.clip(z,-500,500))));t=float(m['threshold'][0]);return {'available':True,'probability':round(p,4),'threshold':t,'trained_prediction':'HALLUCINATED' if p>=t else 'GROUNDED','model':'V10.8 supervised response fusion','scope':'English RAGTruth response screening; not semantic verification or web calibrated probability','test_metrics_file':'models/v108_response_fusion_metrics.json'}
