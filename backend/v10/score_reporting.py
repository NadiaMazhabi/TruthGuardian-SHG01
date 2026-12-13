"""Independent, finite model scores. Never substitute evidence verdicts for probabilities."""
import math
from numbers import Real


def probability(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value)) and 0 <= float(value) <= 1


def component(name, fn, *, kind='mapping', fallback_reason=None):
    """Isolate failures; cooperative cancellation (BaseException) still propagates."""
    try:
        result=fn()
        if result is None:
            return {'available':False,'reason':fallback_reason or f'{name} returned no result','status':'unavailable'}
        if not isinstance(result,dict):
            raise ValueError('Expected a structured result')
        result=dict(result)
        if kind=='uncertainty':
            if not all(probability(result.get(k)) for k in ('mean_probability','std_probability')):
                raise ValueError('Invalid uncertainty statistics')
            result['available']=True
        if result.get('available'):
            if kind=='probability':
                if not probability(result.get('probability')):raise ValueError('Invalid model probability')
                if 'confidence' in result and not probability(result['confidence']):raise ValueError('Invalid model confidence')
            if kind=='claim':
                probs=result.get('probabilities',{})
                if not probs or not all(probability(v) for v in probs.values()) or abs(sum(probs.values())-1)>0.002:
                    raise ValueError('Invalid claim probability distribution')
                if result.get('prediction') not in probs or probs[result['prediction']]<max(probs.values()):raise ValueError('Invalid claim label')
                if not all(probability(t.get('probability')) for t in result.get('suspicious_tokens',[])):
                    raise ValueError('Invalid token probability')
            if kind=='error_types' and not all(probability(t.get('benchmark_probability')) for t in result.get('types',[])):
                raise ValueError('Invalid error type probability')
            result['status']='scored'
        else:
            result.update(available=False,status='unavailable')
            result['reason']=result.get('reason') or fallback_reason or f'{name} did not produce a score'
            if kind=='probability':result.update(probability=None,confidence=None)
        return result
    except Exception as exc:
        return {'available':False,'status':'error','reason':f'{name}: {type(exc).__name__}: {str(exc)[:240]}',**({'probability':None,'confidence':None} if kind=='probability' else {})}


def validate_nli(score):
    if score is None:return None
    if not isinstance(score,dict):raise ValueError('Invalid NLI result')
    scores=score.get('scores',{});labels=('SUPPORTED','CONTRADICTED','INSUFFICIENT_EVIDENCE')
    if set(scores)!=set(labels) or not all(probability(scores[k]) for k in labels) or abs(sum(scores.values())-1)>0.002:
        raise ValueError('Invalid NLI probability distribution')
    if score.get('label') not in labels or scores[score['label']]<max(scores.values()):raise ValueError('Invalid NLI label')
    return score


def nli_summary(claims,ready,error=None):
    pairs=[p for c in claims for p in c.get('nli',[])]
    accepted=[c['nli_selected'] for c in claims if c.get('nli_selected')]
    errors=list(dict.fromkeys(e for c in claims for e in c.get('nli_errors',[])))
    eligible=[p for p in pairs if p.get('relation_eligible',True)]
    if accepted:state='accepted'
    elif eligible:state='inconclusive'
    elif pairs:state='rejected'
    elif errors:state='inference_error'
    elif not ready:state='unavailable'
    else:state='no_pair'
    return {'state':state,'model_ready':ready,'load_error':error,'inference_errors':errors,'scored_pairs':len(pairs),'eligible_pairs':len(eligible),'rejected_pairs':len(pairs)-len(eligible),'accepted_pairs':len(accepted),'claims_scored':sum(bool(c.get('nli')) for c in claims),'scope':'Pair-level scores only; rejected passages are not evidence. No global NLI probability.'}


def select_screening(report):
    """One shared headline contract for UI, JSON and printed report."""
    dl=report.get('deep_learning',{});ml=report.get('hallucination_risk',{})
    for key in ('semantic_fusion','consensus','aggregate','response'):
        m=dl.get(key,{})
        if m.get('available') and probability(m.get('probability')) and probability(m.get('confidence')) and (key not in ('consensus','aggregate') or m.get('validation_selected')):
            return {'available':True,'family':'DL','source':key,'model':m.get('model') or key,'probability':m['probability'],'confidence':m['confidence'],'prediction':m.get('prediction'),'scope':m.get('scope'),'note':'Screening prediction, not confidence in the evidence verdict.'}
    confidence=report.get('confidence',{}).get('screening_confidence')
    if ml.get('available') and probability(ml.get('probability')) and probability(confidence):
        return {'available':True,'family':'ML','source':'classical','model':ml.get('model'),'probability':ml['probability'],'confidence':confidence,'prediction':ml.get('trained_prediction'),'scope':ml.get('scope'),'note':'Classical screening fallback; not evidence confidence.'}
    return {'available':False,'family':None,'probability':None,'confidence':None,'reason':dl.get('response',{}).get('reason') or dl.get('aggregate',{}).get('reason') or ml.get('reason') or 'No validated screening score for this input.'}
