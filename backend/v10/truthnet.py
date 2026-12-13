"""Portable inference of a PyTorch-trained three-head network. No startup training."""
from functools import lru_cache
from pathlib import Path
import hashlib,re
import numpy as np
from .learned_relation import features as relation_features,LABELS
from .text_robustness import canonical
ROOT=Path(__file__).resolve().parents[2]; WEIGHTS=ROOT/'models/truthnet_v1011.npz'
DIM=256; TOKENS=64; VOCAB=4096
TOKEN_RE=re.compile(r'[^\W_]+|[^\w\s]',re.UNICODE)
@lru_cache(maxsize=1)
def vectorizer():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(n_features=DIM,ngram_range=(1,2),alternate_sign=True,norm='l2',token_pattern=r'(?u)\b\w+\b',dtype=np.float32)
def text_vectors(texts):return vectorizer().transform([canonical(t)[:12000] for t in texts]).toarray().astype(np.float32)
def pair_input(question,answer,context):
    q,a,e=text_vectors([question[:1000],answer[:2500],context[:12000]])
    return np.concatenate([q,a,e,a*e,np.abs(a-e),relation_features(answer,context)]).astype(np.float32)
@lru_cache(maxsize=100000)
def token_id(t):return 1+int.from_bytes(hashlib.blake2b(canonical(t).encode(),digest_size=4).digest(),'little')%(VOCAB-1)
def token_inputs(answer,context):
    matches=list(TOKEN_RE.finditer(answer))[:TOKENS]; words=set(canonical(t.group()) for t in TOKEN_RE.finditer(context[:12000]));ids=np.zeros(TOKENS,np.int64); aux=np.zeros((TOKENS,6),np.float32); offsets=[]
    for i,m in enumerate(matches):
        t=m.group(); c=canonical(t); ids[i]=token_id(t);aux[i]=[float(c in words),float(t.isdigit()),float(t[:1].isupper()),float(t.isalpha()),min(len(t),20)/20,i/max(1,len(matches)-1)]; offsets.append((m.start(),m.end(),t))
    return ids,aux,offsets
def relu(x):return np.maximum(x,0)
def softmax(x):
    x=np.asarray(x);e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-60,60)))
def linear(x,m,name):return x@m[name+'.weight'].T+m[name+'.bias']
def trunk(x,m):
    x=np.asarray(x,dtype=np.float32).copy(); x[..., -28:]=(x[..., -28:]-m['feature_mean'])/m['feature_scale']
    for name in ('fc1','fc2','fc3'):x=relu(linear(x,m,name))
    return x
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as z:m={k:z[k].copy() for k in z.files}
        if m['fc1.weight'].shape[1]!=5*DIM+28:return None
        return m
    except (OSError,ValueError,KeyError):return None
def token_logits(h,ids,aux,m):
    emb=m['token_embed.weight'][ids]; zero=np.zeros_like(emb[:1]); left=np.concatenate([zero,emb[:-1]]);right=np.concatenate([emb[1:],zero]);t=np.concatenate([emb,left,right,aux,np.broadcast_to(h,(len(ids),len(h)))],axis=-1)
    return linear(relu(linear(t,m,'token_fc')),m,'token_head')[...,0]
def response(question,answer,context,language):
    m=load()
    if language!='en':return {'available':False,'reason':'English-only TruthNet training domain; multilingual probability not validated.'}
    if not context.strip():return {'available':False,'reason':'No usable evidence text for grounded screening.'}
    if m is None:return {'available':False,'reason':'TruthNet response weights missing or incompatible.'}
    z=float(linear(trunk(pair_input(question,answer,context),m),m,'response_head')[0]);p=float(sigmoid(z*m['response_cal_coef'][0]+m['response_cal_bias'][0]));t=float(m['response_threshold'][0]);
    return {'available':True,'model':'TruthNet neural response head','probability':round(p,5),'threshold':t,'prediction':'HALLUCINATED' if p>=t else 'GROUNDED','confidence':round(p if p>=t else 1-p,5),'scope':'RAGTruth English screening; not calibrated for web or other languages'}
def claim(question,answer,context,language,offset=0):
    m=load()
    if language!='en':return {'available':False,'reason':'English-only TruthNet training domain.'}
    if not context.strip():return {'available':False,'reason':'No usable evidence text.'}
    if m is None:return {'available':False,'reason':'TruthNet claim weights missing or incompatible.'}
    h=trunk(pair_input(question,answer,context),m);p=softmax(linear(h,m,'claim_head')/float(m['claim_temperature'][0]));ids,aux,spans=token_inputs(answer,context);tp=sigmoid(token_logits(h,ids,aux,m)*m['token_cal_coef'][0]+m['token_cal_bias'][0]);threshold=float(m['token_threshold'][0]);probs={k:round(float(v),5) for k,v in zip(LABELS,p)}
    predicted=[{'start':offset+a,'end':offset+b,'text':s,'probability':round(float(v),5)} for (a,b,s),v in zip(spans,tp) if v>=threshold]
    return {'available':True,'model':'TruthNet shared encoder / claim & token heads','prediction':max(probs,key=probs.get),'probabilities':probs,'suspicious_tokens':predicted,'token_threshold':threshold,'tokens_scored':len(spans),'truncated':len(list(TOKEN_RE.finditer(answer)))>TOKENS,'scope':'RAGTruth annotated English screening only; neural spans are candidates, not evidence-proven errors'}

def raw_aggregate(question,answer,context,m):
    """Evidence-conditioned neural aggregation; all runtime sentences, no gold labels.
    Raw logits avoid training a fusion model on calibrated outputs from the same fold.
    """
    from .spans import sentence_spans
    parts=sentence_spans(answer,max_claims=30)
    x=np.stack([pair_input(question,answer,context)]+[pair_input(question,p['text'],context) for p in parts])
    h=trunk(x,m);r=float(linear(h[0],m,'response_head')[0]);p=softmax(linear(h[1:],m,'claim_head'))
    if len(p)==0:p=np.zeros((1,3),dtype=np.float32)
    token=[]
    for i,part in enumerate(parts):
        ids,aux,spans=token_inputs(part['text'],context)
        if spans:token.extend(sigmoid(token_logits(h[i+1],ids,aux,m)[:len(spans)]).tolist())
    token=token or [0.0]
    return np.r_[r,p.mean(0),p.max(0),p.min(0),np.mean(token),np.max(token),np.log1p(len(parts)),np.log1p(len(answer))].astype(np.float32)

@lru_cache(maxsize=1)
def load_aggregate():
    try:
        with np.load(ROOT/'models/truthnet_aggregate.npz',allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None

def aggregate_logits(x,m):
    h=(x-m['mean'])/m['scale'];h=relu(linear(h,m,'0'));h=relu(linear(h,m,'3'));return linear(h,m,'6')[...,0]

def aggregate(question,answer,context,language):
    base=load();m=load_aggregate()
    if language!='en':return {'available':False,'reason':'English-only TruthNet aggregation training domain.'}
    if not context.strip():return {'available':False,'reason':'No usable evidence text.'}
    if base is None or m is None:return {'available':False,'reason':'TruthNet base or aggregation weights missing or incompatible.'}
    f=raw_aggregate(question,answer,context,base);z=aggregate_logits(f,m);p=float(sigmoid(z*m['cal_coef'][0]+m['cal_bias'][0]));t=float(m['threshold'][0]);return {'available':True,'model':'TruthNet neural aggregation (response, claim and token features)','probability':round(p,5),'threshold':t,'prediction':'HALLUCINATED' if p>=t else 'GROUNDED','confidence':round(p if p>=t else 1-p,5),'validation_selected':bool(m['enabled'][0]),'scope':'English RAGTruth only, no NLI/LLM inputs in this trained aggregate; not final evidence risk'}

def mc_uncertainty(question,answer,context,language,samples=16):
    m=load()
    if m is None or language!='en' or not context.strip():return None
    x=pair_input(question,answer,context);x[-28:]=(x[-28:]-m['feature_mean'])/m['feature_scale'];h=np.repeat(x[None,:],samples,axis=0);rng=np.random.default_rng()
    for name in ('fc1','fc2','fc3'):
        h=relu(linear(h,m,name));h=h*(rng.random(h.shape)>=.18)/.82
    z=linear(h,m,'response_head').ravel();p=sigmoid(z*m['response_cal_coef'][0]+m['response_cal_bias'][0]);return {'method':'Monte Carlo dropout (16 stochastic passes)','samples':samples,'mean_probability':round(float(p.mean()),5),'std_probability':round(float(p.std()),5),'note':'Model variability, not a calibrated probability of correctness'}

@lru_cache(maxsize=1)
def runtime_health():
    """Tiny actual forward passes, independent of weights-present checks."""
    from .score_reporting import component
    args=('What gas is released?', 'Oxygen.', 'Photosynthesis releases oxygen.', 'en')
    return {
        'response':component('TruthNet response',lambda:response(*args),kind='probability'),
        'aggregate':component('TruthNet aggregate',lambda:aggregate(*args),kind='probability'),
        'uncertainty':component('Monte Carlo dropout',lambda:mc_uncertainty(*args),kind='uncertainty'),
    }
