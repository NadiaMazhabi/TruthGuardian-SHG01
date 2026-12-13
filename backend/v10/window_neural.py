"""Research-only neural claim classifier with relevance windows. No evidence verdict."""
import numpy as np,re
from functools import lru_cache
from pathlib import Path
from .learned_relation import sets,pair,LABELS
from .windowed import relevant_context
ROOT=Path(__file__).resolve().parents[2]
@lru_cache(maxsize=1)
def vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(n_features=128,ngram_range=(1,2),alternate_sign=True,norm='l2',dtype=np.float32)
def features(claim,context):
    ctx=relevant_context(claim,context,limit=12000);a=sets(claim)
    windows=[x for x in re.split(r'(?<=[.!?])\s+|\n+',ctx) if x.strip()]
    # Score local windows for comparison; don't confuse overlap with truth.
    candidates=[(pair(a,sets(x[:1500])),x[:1500]) for x in windows] or [(pair(a,sets(ctx)),ctx)]
    candidates.sort(key=lambda x:(x[0][0]+.5*x[0][2],x[0][1]),reverse=True)
    top=candidates[:3];top+= [top[-1]]*(3-len(top));v=vectorizer().transform([claim]+[x[1] for x in top]).toarray();e=v[1:];q=v[0]
    return np.concatenate((q,e.mean(0),np.max(np.abs(e-q),axis=0),(e*q).mean(0),*[x[0] for x in top],pair(a,sets(ctx)))).astype(np.float32)
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(ROOT/'models/window_neural_v1018.npz',allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None
def logits(x,m):
    h=(x-m['mean'])/m['scale'];h=np.maximum(h@m['0.weight'].T+m['0.bias'],0);h=np.maximum(h@m['3.weight'].T+m['3.bias'],0);return h@m['6.weight'].T+m['6.bias']
def predict(claim,context,language,*,features_row=None):
    m=load()
    if not m or language!='en' or not context.strip():return {'available':False,'reason':'English windowed research classifier unavailable.'}
    z=logits(features(claim,context) if features_row is None else features_row,m)/float(m['temperature'][0]);p=np.exp(z-z.max());p=p/p.sum();return {'available':True,'model':'Windowed neural claim research candidate','prediction':LABELS[int(p.argmax())],'probabilities':dict(zip(LABELS,map(float,p))),'scope':'Historical annotated RAGTruth; not atomic entailment or final evidence risk','research_only':True}
