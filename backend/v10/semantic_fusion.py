"""Optional final neural fusion from independently labelled *actual* engine traces.
Absent/mismatched model => unavailable. No default fake NLI/LLM score, no label override.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import hashlib,json,os
ROOT=Path(__file__).resolve().parents[2]; WEIGHTS=ROOT/'models/truthnet_semantic_fusion.npz'
FEATURE_NAMES=['neural_response_p','neural_response_available','neural_aggregate_p','neural_aggregate_available','classical_p','classical_available','neural_claim_support_mean','neural_claim_conflict_mean','neural_claim_unsupported_mean','neural_claim_coverage','token_candidate_fraction','nli_support_mean','nli_conflict_max','nli_neutral_mean','nli_pair_coverage','llm_supported_fraction','llm_conflict_fraction','llm_coverage','fact_support_fraction','fact_checked_fraction','retrieval_coverage','log_claim_count','agent_missing_ref_fraction']
def features(report):
    """Missing evidence uses zeros with coverage flags. Counts are features, not probabilities."""
    cs=report.get('claims',[]);dl=report.get('deep_learning',{});n=dl.get('response',{});a=dl.get('aggregate',{});ml=report.get('hallucination_risk',{});N=max(1,len(cs));nc=[x['truthnet'] for x in cs if x.get('truthnet',{}).get('available')];p=[x['probabilities'] for x in nc];nm=[float(np.mean([x[k] for x in p])) if p else 0. for k in ('SUPPORTED_SCREEN','CONFLICT_SCREEN','UNSUPPORTED_SCREEN')];tokens=sum(len(x.get('suspicious_tokens',[])) for x in nc)/max(1,sum(x.get('tokens_scored',0) for x in nc));pairs=[z for c in cs for z in c.get('nli',[]) if z.get('relation_eligible',True)];ns=[z['scores'] for z in pairs];ll=[[v.get('label') for v in c.get('llm_votes',[]) if v.get('verified_quote')] for c in cs];flat=[v for x in ll for v in x];fact=report.get('factual_support',{});logs=report.get('agent_trace',[])
    # NLI and LLM missingness is explicitly represented; only real recorded outputs used.
    vals=[n.get('probability') or 0.,float(bool(n.get('available'))),a.get('probability') or 0.,float(bool(a.get('available'))),ml.get('probability') or 0.,float(bool(ml.get('available'))),*nm,len(nc)/N,tokens,float(np.mean([s['SUPPORTED'] for s in ns])) if ns else 0.,float(max([s['CONTRADICTED'] for s in ns],default=0.)),float(np.mean([s['INSUFFICIENT_EVIDENCE'] for s in ns])) if ns else 0.,sum(any(z.get('relation_eligible',True) for z in c.get('nli',[])) for c in cs)/N,flat.count('SUPPORTED')/max(1,len(flat)),flat.count('CONTRADICTED')/max(1,len(flat)),sum(bool(x) for x in ll)/N,fact.get('ratio_of_all_claims') or 0.,fact.get('assessed_count',0)/N,sum(bool(c.get('retrieved_passages')) for c in cs)/N,np.log1p(len(cs)),sum(bool(x.get('missing_document_ids')) for x in logs)/max(1,len(logs))]
    return np.asarray(vals,np.float32)
@lru_cache(maxsize=1)
def code_fingerprint():
    files=[ROOT/'backend/v10'/n for n in ('engine.py','atomic.py','evidence_guard.py','search.py','independent_qa.py','truthnet.py','windowed.py','semantic_fusion.py')]
    files += [ROOT/'models'/n for n in ('truthnet_v1011.npz','truthnet_aggregate.npz','v108_context_boost.npz','v10_ragtruth_response_portable.npz','v10_response_meta.npz')]
    return hashlib.sha256(''.join(hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'missing' for p in files).encode()).hexdigest()
def signature(report):
    e=report.get('engines',{});r=report.get('retrieval',{})
    config={'engine':report.get('version'),'code_weights':code_fingerprint(),'declared_checkpoint_revisions':os.getenv('TG_FUSION_RUNTIME_ID',''),'language':report.get('language_detected'),'scope':report.get('assessment_scope'),'nli_ready':bool(e.get('nli_ready')),'reviewer':e.get('llm_provider','disabled'),'reviewer_models':e.get('reviewer_model_ids',[]),'challenger':e.get('independent_challenger'),'dense_ready':bool(r.get('dense_ready')),'retrieval_mode':r.get('mode'),'search_mode':r.get('search_mode'),'mode':report.get('mode')}
    return hashlib.sha256(json.dumps(config,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
@lru_cache(maxsize=1)
def load():
    try:
        with np.load(WEIGHTS,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    except (OSError,ValueError):return None
def logits(x,m):
    h=(x-m['mean'])/m['scale'];h=np.maximum(h@m['0.weight'].T+m['0.bias'],0);h=np.maximum(h@m['3.weight'].T+m['3.bias'],0);return (h@m['6.weight'].T+m['6.bias'])[...,0]
def predict(report):
    m=load()
    if m is None:return {'available':False,'reason':'No independently validated full-judge fusion trained yet; see notebooks/14_full_judge_fusion.ipynb.'}
    if not os.getenv('TG_FUSION_RUNTIME_ID') or not bool(m['enabled'][0]) or signature(report)!=str(m['signature'][0]):return {'available':False,'reason':'Fusion validation gate or exact runtime configuration mismatch.'}
    x=features(report);z=float(logits(x,m));p=float(1/(1+np.exp(-np.clip(z*m['cal_coef'][0]+m['cal_bias'][0],-60,60))));t=float(m['threshold'][0]);return {'available':True,'probability':round(p,5),'threshold':t,'prediction':'HALLUCINATED' if p>=t else 'GROUNDED','confidence':round(p if p>=t else 1-p,5),'scope':'Calibrated on independently labelled trace dataset and matching configuration only; not guaranteed truth.'}
