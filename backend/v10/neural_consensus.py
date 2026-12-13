"""Independent seed consensus; only validation-selected weights may supply the headline screening score."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import truthnet as rt
ROOT=Path(__file__).resolve().parents[2]
@lru_cache(maxsize=1)
def load_refined():
    try:
        with np.load(ROOT/'models/refine_candidate/truthnet_v1011.npz',allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(ROOT/'models/truthnet_consensus.npz',allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None
def raw_pair(question,answer,context,base,refined):
    from .spans import sentence_spans
    parts=sentence_spans(answer,max_claims=30)
    x=np.stack([rt.pair_input(question,answer,context)]+[rt.pair_input(question,p['text'],context) for p in parts]);tokens=[rt.token_inputs(p['text'],context) for p in parts];out=[]
    for m in (base,refined):
        h=rt.trunk(x,m);r=float(rt.linear(h[0],m,'response_head')[0]);p=rt.softmax(rt.linear(h[1:],m,'claim_head'))
        if len(p)==0:p=np.zeros((1,3),dtype=np.float32)
        tok=[]
        for i,(ids,aux,spans) in enumerate(tokens):
            if spans:tok.extend(rt.sigmoid(rt.token_logits(h[i+1],ids,aux,m)[:len(spans)]).tolist())
        tok=tok or [0.0];out.append(np.r_[r,p.mean(0),p.max(0),p.min(0),np.mean(tok),np.max(tok),np.log1p(len(parts)),np.log1p(len(answer))])
    return np.concatenate(out).astype(np.float32)
def predict(question,answer,context,language):
    base=rt.load();new=load_refined();m=load()
    if base is None or new is None or m is None or language!='en' or not context.strip():return {'available':False}
    x=raw_pair(question,answer,context,base,new);z=rt.aggregate_logits(x,m);p=float(rt.sigmoid(z*m['cal_coef'][0]+m['cal_bias'][0]));t=float(m['threshold'][0]);return {'available':True,'model':'TruthNet two-seed neural consensus','probability':round(p,5),'threshold':t,'prediction':'HALLUCINATED' if p>=t else 'GROUNDED','confidence':round(p if p>=t else 1-p,5),'validation_selected':bool(m['enabled'][0]),'scope':'English RAGTruth screening; not a calibrated evidence verdict or web risk.'}
