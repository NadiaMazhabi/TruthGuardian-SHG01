"""Fault injection and real local weights; no fabricated benchmark improvement."""
import math
import pytest
from backend.challenge10 import ChallengeInput
from backend.v10 import engine,truthnet
from backend.v10.score_reporting import component,validate_nli,nli_summary
from backend.v10.cancellation import AnalysisCancelled
from fastapi.testclient import TestClient
from backend.api import app

Q='What is the capital of Turkey?'
DOC='Ankara is the capital of Turkey.'
BAD='The capital of Turkey is Istanbul.'
IRRELEVANT='The Eiffel Tower is located in Paris, France.'

def req(answer=BAD,doc=DOC,question=Q,language='en'):
    return ChallengeInput(question=question,ai_answer=answer,retrieved_documents=[doc] if doc else [],language=language)

def analyze(r=None):return engine.analyze(r or req(),provider='off',web_opt_in=False)
def fail(*a,**k):raise RuntimeError('intentional failure')

@pytest.mark.parametrize('which',['aggregate','mc_uncertainty'])
def test_neural_failure_keeps_successful_response(monkeypatch,which):
    monkeypatch.setattr(truthnet,which,fail)
    r=analyze();dl=r['deep_learning']
    assert dl['response']['available'] and 0<=dl['response']['probability']<=1
    assert r['grounded_or_hallucinated']=='HALLUCINATED'
    broken=dl['aggregate'] if which=='aggregate' else dl['uncertainty_status']
    assert broken['status']=='error' and 'intentional failure' in broken['reason']
    assert r['evidence_risk']['probability'] is None

def test_response_failure_does_not_remove_aggregate(monkeypatch):
    monkeypatch.setattr(truthnet,'response',fail)
    d=analyze()['deep_learning']
    assert not d['response']['available'] and d['aggregate']['available']

def test_classical_ensemble_failure_preserves_base(monkeypatch):
    monkeypatch.setattr(engine,'response_meta',fail)
    r=analyze();assert r['hallucination_risk']['available']
    assert r['hallucination_risk']['probability']==r['deep_learning']['classical_base']['probability']
    assert r['deep_learning']['classical_ensemble']['status']=='error'

def test_classical_failure_preserves_neural_and_verdict(monkeypatch):
    monkeypatch.setattr(engine,'trained_risk',fail)
    r=analyze();assert r['deep_learning']['response']['available'] and not r['hallucination_risk']['available']
    assert r['grounded_or_hallucinated']=='HALLUCINATED'

@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-0.1,1.1,'0.5',True])
def test_reject_invalid_probability(bad):
    r=component('test',lambda:{'available':True,'probability':bad},kind='probability')
    assert not r['available'] and r['status']=='error' and r['probability'] is None

def test_zero_is_valid():
    assert component('test',lambda:{'available':True,'probability':0.0},kind='probability')['available']

def test_cancel_not_swallowed():
    def cancel():raise AnalysisCancelled()
    with pytest.raises(AnalysisCancelled):component('test',cancel)

def test_raw_nli_inconclusive_visible(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a:{'label':'CONTRADICTED','scores':{'CONTRADICTED':.79,'SUPPORTED':.12,'INSUFFICIENT_EVIDENCE':.09}})
    r=analyze();assert r['claims'][0]['nli_selected'] is None
    assert r['claims'][0]['nli'][0]['scores']['CONTRADICTED']==.79
    assert r['nli_summary']['state']=='inconclusive' and r['nli_summary']['scored_pairs']>=1

def test_rejected_nli_probability_preserved_not_verdict(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a:{'label':'CONTRADICTED','scores':{'CONTRADICTED':.99,'SUPPORTED':.005,'INSUFFICIENT_EVIDENCE':.005}})
    r=analyze(req(doc=IRRELEVANT));assert r['nli_summary']['state']=='rejected' and r['nli_summary']['accepted_pairs']==0
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED' and r['claims'][0]['evidence'] is None

def test_nli_exception_reported_and_evidence_survives(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',fail)
    r=analyze();assert r['nli_summary']['state']=='inference_error'
    assert r['grounded_or_hallucinated']=='HALLUCINATED' and r['nli_summary']['inference_errors']

def test_invalid_nli_distribution_not_serialized(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a:{'label':'CONTRADICTED','scores':{'CONTRADICTED':float('nan'),'SUPPORTED':.1,'INSUFFICIENT_EVIDENCE':.1}})
    r=analyze();assert not r['claims'][0]['nli'] and r['nli_summary']['state']=='inference_error'

def test_no_evidence_no_fabricated_risk():
    r=analyze(req(doc=''));assert r['hallucination_risk']['probability'] is None
    assert not r['deep_learning']['response']['available'] and 'evidence' in r['deep_learning']['response']['reason'].lower()
    assert r['nli_summary']['scored_pairs']==0

def test_farsi_has_clear_limitation_not_fake_probability():
    r=analyze(req('تهران','تهران پایتخت ایران است.','پایتخت ایران کجاست؟','auto'))
    assert r['language_detected']=='fa' and not r['deep_learning']['response']['available']
    assert 'multilingual' in r['deep_learning']['response']['reason']

@pytest.mark.parametrize('question,answer,doc',[('Who wrote Les Misérables?','Victor Hugo','Victor Hugo wrote Les Misérables.'),('What is the capital of the United States?','Washington D.C.','Washington D.C. is the capital of the United States.'),('Which band released the song?','BTS','BTS released the song.')])
def test_short_answer_inherits_english_question(question,answer,doc):
    r=analyze(req(answer,doc,question,'auto'))
    assert r['language_detected']=='en' and r['deep_learning']['response']['available']

def test_real_portable_model_smoke_health():
    with TestClient(app) as c:
        d=c.get('/api/v10/status?refresh=true').json()
    assert d['truthnet_runtime_health']['response']['available']
    assert d['truthnet_runtime_health']['aggregate']['available']
    assert d['truthnet_runtime_health']['uncertainty']['available']

def test_headline_fallback_and_model_name(monkeypatch):
    monkeypatch.setattr(truthnet,'aggregate',fail)
    r=analyze();s=r['screening_summary'];assert s['source']=='response' and s['family']=='DL'
    assert s['probability']==r['deep_learning']['response']['probability'] and s['confidence']==r['deep_learning']['response']['confidence']
    monkeypatch.setattr(truthnet,'response',fail)
    r=analyze();s=r['screening_summary'];assert s['family']=='ML' and s['probability']==r['hallucination_risk']['probability']

def test_invalid_claim_scores_cannot_break_report(monkeypatch):
    monkeypatch.setattr(truthnet,'claim',lambda *a:{'available':True,'prediction':'SUPPORTED_SCREEN','probabilities':{'SUPPORTED_SCREEN':float('nan')}})
    r=analyze();assert r['claims'][0]['truthnet']['status']=='error' and r['grounded_or_hallucinated']=='HALLUCINATED'
    assert r['deep_learning']['response']['available']

def test_external_nli_diagnostics_separate(monkeypatch):
    monkeypatch.setattr(engine,'gather',lambda *a,**k:([{'id':'W1','title':'Turkey','url':'https://example.test','excerpt':DOC}],[]))
    monkeypatch.setattr(engine,'run_nli',lambda p,c:{'label':'CONTRADICTED','scores':{'CONTRADICTED':.99,'SUPPORTED':.005,'INSUFFICIENT_EVIDENCE':.005}})
    r=engine.analyze(req(doc=IRRELEVANT),provider='off',web_opt_in=True)
    assert r['nli_summary']['state']=='rejected' and r['external_nli_summary']['state']=='accepted'
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED'
