"""Validation-gated neural RAG reranker. Never a truth verdict."""
from pathlib import Path
from functools import lru_cache
import re,numpy as np
from .evidence_ranker import features
ROOT=Path(__file__).resolve().parents[2]; WEIGHTS=ROOT/'models/truthnet_reranker.npz'
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None
def logits(x,m):
    h=(x-m['mean'])/m['scale']
    for i in ('0','3'):h=np.maximum(h@m['net.'+i+'.weight'].T+m['net.'+i+'.bias'],0)
    return (h@m['net.6.weight'].T+m['net.6.bias']).ravel()
def rank(claim,question,passages):
    m=load()
    if m is None or not bool(m['enabled'][0]) or not passages:return None
    rows=[]
    for p in passages:
        ss=[s for s in re.split(r'(?<=[.!?])\s+|\n+',p['text']) if s.strip()][:40] or [p['text']]
        rows.append(float(logits(np.stack([features(claim,question,s) for s in ss]),m).max()))
    return rows
