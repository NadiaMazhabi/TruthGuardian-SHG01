"""Lightweight supervised evidence ranker, trained on annotated RAGBench pairs.
Ranks retrieval candidates only. A support annotation is not an NLI judgment.
"""
from functools import lru_cache
from pathlib import Path
import math,re
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
WEIGHTS=ROOT/'models/v108_evidence_ranker.npz'
STOP=set('the a an is are was were of to in on for and or it this that as by with from at be has have had will would could should their its they he she what which where how who when does do did can'.split())
def tokens(s):
    return [t for t in re.findall(r'[^\W_]+',str(s).casefold()) if t not in STOP]
def similarity(a,b):
    aw=set(a);bw=set(b);ap=set(zip(a,a[1:]));bp=set(zip(b,b[1:]));return [len(aw&bw)/max(1,len(aw)),len(aw&bw)/max(1,len(aw|bw)),len(ap&bp)/max(1,len(ap)),len(aw&bw)/max(1,len(bw))]
def features(claim,question,passage):
    a=tokens(claim);q=tokens(question);b=tokens(passage);an={x for x in a if x.isdigit()};bn={x for x in b if x.isdigit()}
    return np.array([*similarity(a,b),*similarity(q,b),len(an&bn)/max(1,len(an)),int(bool(an and bn and not an&bn)),math.log1p(len(b)),math.log1p(len(a)),int(bool(set(a)&{'not','never','no'})!=bool(set(b)&{'not','never','no'}))],dtype=float)
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None

def rank(claim,question,passages):
    m=load()
    if m is None or not bool(m['enabled'][0]) or not passages:return None
    # Score the most relevant constituent sentence within each passage.
    rows=[]
    for p in passages:
        sentences=[s for s in re.split(r'(?<=[.!?])\s+|\n+',p['text']) if s.strip()][:40] or [p['text']]
        x=np.stack([features(claim,question,t) for t in sentences]);z=((x-m['mean'])/m['scale'])@m['coef'].ravel()+float(m['intercept'][0]);rows.append(float(np.max(z)))
    return rows
