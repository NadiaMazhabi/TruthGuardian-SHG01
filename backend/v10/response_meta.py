"""Portable learned response classifier combining lexical and context features."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .learned_relation import features
import re

def benchmark_sentence_spans(text,max_claims=30):
    """Frozen training-time segmentation; UI offsets may evolve independently."""
    rows=[]
    for m in re.finditer(r'[^.!?؟\n]+(?:[.!?؟]+|$)',text):
        t=m.group().strip()
        if len(t)>=5:rows.append({'text':t})
        if len(rows)>=max_claims:break
    return rows or ([{'text':text.strip()}] if text.strip() else [])
ROOT=Path(__file__).resolve().parents[2]; WEIGHTS=ROOT/'models/v10_response_meta.npz'
def context_features(answer,context):
    spans=benchmark_sentence_spans(answer,30); fs=np.stack([features(x['text'],context) for x in spans] or [features(answer,context)])
    return np.r_[fs.mean(0),fs.min(0),fs.max(0),np.log1p(len(fs))]
def sigmoid(x):return float(1/(1+np.exp(-np.clip(x,-500,500))))
def logit(x):x=np.clip(x,1e-5,1-1e-5);return np.log(x/(1-x))
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
    except (OSError,ValueError):return None
def predict(answer,context,base_probability):
    m=load()
    if m is None or base_probability is None or not context.strip():return None
    x=(context_features(answer,context)-m['mean'])/m['scale']; z=float(m['coef'].ravel()@x+m['intercept'][0]); p=sigmoid(z);combined=sigmoid(float(m['meta_coef'].ravel()@np.array([logit(base_probability),logit(p)])+m['meta_intercept'][0]));threshold=float(m['threshold'][0]);return {'available':True,'probability':round(combined,4),'threshold':threshold,'trained_prediction':'HALLUCINATED' if combined>=threshold else 'GROUNDED','model':'V10.1 learned response ensemble (context features + original classifier)','scope':'English RAGTruth validation-fitted ensemble; not semantic verification or universal truth probability','test_metrics_file':'models/v10_response_meta_metrics.json','base_probability':base_probability,'context_model_probability':round(p,4)}
