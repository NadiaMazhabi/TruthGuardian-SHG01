"""Portable trained context-claim screening, not entailment proof."""
import re,math
from pathlib import Path
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; WEIGHTS=ROOT/'models/v10_context_claim.npz'
LABELS=['SUPPORTED_SCREEN','CONFLICT_SCREEN','UNSUPPORTED_SCREEN']
STOP=set('the a an is are was were of to in on for and or it this that as by with from at be has have had will would could should their its they he she'.split());NEG={'not','no','never','without','cannot','neither','none','nor'}
def sets(t):
    w=re.findall(r'[^\W_]+',t.casefold());c=[v for v in w if v not in STOP];return set(c),set(zip(c,c[1:])),set(re.findall(r'\b\d+(?:[.,]\d+)?\b',t)),bool(set(w)&NEG)
def pair(a,b):
    aw,ab,an,ag=a;bw,bb,bn,bg=b
    return [len(aw&bw)/max(1,len(aw)),len(aw&bw)/max(1,len(aw|bw)),len(ab&bb)/max(1,len(ab)),len(an&bn)/max(1,len(an)),len(an-bn),int(bool(an and bn and not an&bn)),int(ag!=bg),math.log1p(len(bw))]
def features(claim,context):
    a=sets(claim);ctx=context[:12000];full=sets(ctx);sents=re.split(r'(?<=[.!?])\s+|\n+',ctx)[:80];p=[pair(a,sets(s[:1000])) for s in sents if s.strip()] or [pair(a,full)];p.sort(key=lambda x:(x[0]+x[2]*.5,x[1]),reverse=True);return np.array([*p[0],*p[min(1,len(p)-1)],*pair(a,full),math.log1p(len(a[0])),len(a[2]),int(a[3]),math.log1p(len(sents))])
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
    except (OSError,ValueError):return None

def predict(claim,context,language):
    m=load()
    if m is None or language!='en' or not context.strip():return {'available':False}
    x=(features(claim,context)-m['mean'])/m['scale'];z=m['coef']@x+m['intercept'];z-=max(z);p=np.exp(z);p/=p.sum();z=m['cal_coef']@np.log(np.clip(p,1e-8,1))+m['cal_intercept'];z-=max(z);p=np.exp(z);p/=p.sum();result={LABELS[int(k)]:round(float(v),4) for k,v in zip(m['classes'],p)}
    return {'available':True,'prediction':max(result,key=result.get),'probabilities':result,'scope':'English RAGTruth sentence screening; not semantic proof or web-calibrated risk.'}
