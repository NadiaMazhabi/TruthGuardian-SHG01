"""Adversarial upstream results: citations are not accepted merely for confidence."""
import pytest
from backend.challenge10 import ChallengeInput
from backend.v10 import engine
from backend.v10.evidence_guard import eligibility,check_vote
from backend.v10.independent_qa import question_first

PARIS='The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It was completed in 1889.'
ANKARA='Ankara is the capital of Turkey.'
CLAIM='the capital of Turkey is Istanbul.'
Q='What is the capital of Turkey?'
BAD_NLI={'label':'CONTRADICTED','scores':{'CONTRADICTED':.99,'SUPPORTED':.005,'INSUFFICIENT_EVIDENCE':.005}}

def req(docs,claim=CLAIM,q=Q):
    return ChallengeInput(question=q,ai_answer=claim,retrieved_documents=docs,language='en')

def test_exact_screenshot_nli_false_positive(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a: BAD_NLI)
    r=engine.analyze(req([PARIS]),provider='off',web_opt_in=False)
    c=r['claims'][0]
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED'
    assert c['evidence'] is None and c['nli_selected'] is None and c['suspicious_span'] is None
    assert c['nli'][0]['relation_eligible'] is False
    assert c['nli'][0]['scores']['CONTRADICTED']==.99

@pytest.mark.parametrize('claim,expected,span',[(CLAIM,'HALLUCINATED','Istanbul'),('The capital of Turkey is Ankara.','GROUNDED',None)])
def test_wrong_nli_cannot_override_relevant_direct_quote(monkeypatch,claim,expected,span):
    def nli(premise,*a):return BAD_NLI if 'Eiffel' in premise else None
    monkeypatch.setattr(engine,'run_nli',nli)
    r=engine.analyze(req([PARIS,ANKARA],claim),provider='off',web_opt_in=False)
    c=r['claims'][0];assert r['grounded_or_hallucinated']==expected
    assert c['evidence']['quote']==ANKARA and c['evidence']['document_id']=='D2'
    assert (c['suspicious_span'] or {}).get('text')==span
    if span:assert c['suspicious_span']['replacement']=='Ankara'

@pytest.mark.parametrize('claim,quote',[(CLAIM,PARIS),('The capital of Turkey is Ankara.','Paris is the capital of France.'),('Apple was founded in 1976.','Apple Records was founded in 1968.'),('The museum received 500 visitors in 2024.','The museum received 500 visitors in 2023.'),('Canada is located in Africa.','The Eiffel Tower is located in Paris.'),('Photosynthesis releases oxygen.','Apple was founded in 1976.'),('Mars','The Eiffel Tower is in Paris.')])
def test_ineligible_quotes(claim,quote):
    q='What is the largest planet?' if claim=='Mars' else ''
    assert not eligibility(claim,quote,q,'en','en')[0]

@pytest.mark.parametrize('label',['SUPPORTED','CONTRADICTED'])
def test_gate_applies_to_both_semantic_labels(label):
    v={'label':label,'verified_quote':True,'quote':PARIS,'document_id':'D1'}
    r=check_vote(CLAIM,v,[{'id':'D1:P1','document_id':'D1','text':PARIS,'language':'en'}],Q,'en')
    assert not r['verified_quote'] and r['label']=='INSUFFICIENT_EVIDENCE' and r['quote'] is None
    assert r['initial_label']==label

class MisleadingReviewer:
    def ask(self,*args,**kw):return {'document_id':'D1','quote':PARIS,'answer':'Paris','direct':True,'supported':True,'label':'CONTRADICTED','error_span':'Istanbul','replacement':'Paris'}

def test_question_first_rejects_before_comparison():
    votes=question_first(CLAIM,Q,[{'id':'D1:P1','document_id':'D1','text':PARIS}],(MisleadingReviewer(),'fixture'))
    assert votes and all(v['label']=='INSUFFICIENT_EVIDENCE' and not v['verified_quote'] for v in votes)

@pytest.mark.parametrize('mode',['normal','investigate'])
def test_misbehaving_question_first_and_challenger_central_gate(monkeypatch,mode):
    monkeypatch.setattr(engine,'get_llm',lambda *a:((MisleadingReviewer(),'fixture'),'controlled'))
    monkeypatch.setattr(engine,'run_nli',lambda *a:None)
    monkeypatch.setattr(engine,'question_first',lambda *a,**k:[{'label':'CONTRADICTED','verified_quote':True,'document_id':'D1','quote':PARIS,'method':'question_first','relation_audit':{'span':{'start':25,'end':33,'text':'Istanbul','replacement':'Paris'}}}])
    r=engine.analyze(req([PARIS]),provider='auto',web_opt_in=False,mode=mode)
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED' and r['claims'][0]['evidence'] is None
    assert any(v.get('citation_rejected') for v in r['claims'][0]['llm_votes'])

def test_supplied_scope_and_web_scope_kept_separate(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a:BAD_NLI)
    monkeypatch.setattr(engine,'gather',lambda *a,**k:([{'id':'WEB_1','title':'Turkey overview','url':'https://example.test/turkey','excerpt':ANKARA}],[]))
    r=engine.analyze(req([PARIS]),provider='off',web_opt_in=True)
    assert r['assessment_scope']=='supplied_documents' and r['grounded_or_hallucinated']=='REVIEW_REQUIRED'
    assert r['claims'][0]['evidence'] is None
    assert r['external_claims'][0]['evidence']['document_id']=='WEB_1'
    assert r['external_claims'][0]['suspicious_span']['replacement']=='Ankara'

def test_conflicting_year_sources_cannot_be_overridden_by_confident_nli(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a:BAD_NLI)
    r=engine.analyze(req(['Apple was founded in 1976.','Apple was founded in 1977.'],'Apple was founded in 1976.','When was Apple founded?'),provider='off',web_opt_in=False)
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED' and r['claims'][0]['evidence'] is None
