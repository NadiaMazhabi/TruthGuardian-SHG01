"""Real inference path regression tests, not only mocked output formatting."""
import pytest
from backend.challenge10 import ChallengeInput,RetrievedDocument
from backend.v10.direct_evidence import assess_location
from backend.v10 import engine

PARIS='The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France.'
FALSE='The Eiffel Tower is located in New York City.'
TRUE='The Eiffel Tower is located in Paris, France.'
LURE='During its construction, the Eiffel Tower surpassed the Washington Monument and was taller than the Chrysler Building in New York City.'
REPLICA='New York City has a small replica of the Eiffel Tower in Queens.'


def doc(t,id='WEB_1',url='https://en.wikipedia.org/wiki/Eiffel_Tower'):
    return {'id':id,'document_id':id,'text':t,'title':'Eiffel Tower','url':url}


def test_false_location_exact_span():
    x=assess_location(FALSE,[doc(LURE),doc(REPLICA,'WEB_2'),doc(PARIS,'WEB_3')])
    assert x['verdict']=='CONTRADICTED'
    assert x['span']['text']=='New York City'
    assert x['span']['replacement']=='Paris, France'
    assert x['evidence']['document_id']=='WEB_3'
    assert x['evidence']['quote'] in PARIS


def test_true_location_is_supported():
    assert assess_location(TRUE,[doc(PARIS)])['verdict']=='SUPPORTED'


def test_spurious_mentions_not_claim_evidence():
    assert assess_location(FALSE,[doc(LURE),doc(REPLICA)]) is None


def test_comparator_not_hardcoded_to_eiffel_paris():
    assert assess_location('The Aurora Observatory is located in Oslo.',[
        doc('The Aurora Observatory is located in Tromso, Norway.')])['span']['replacement']=='Tromso, Norway'


def test_different_entity_not_allowed():
    assert assess_location(FALSE,[doc('The Chrysler Building is located in New York City.')]) is None


def test_full_engine_with_supplied_document_and_no_llm():
    req=ChallengeInput(question='Where is the Eiffel Tower located?',ai_answer=FALSE,
        retrieved_documents=[RetrievedDocument(id='D1',text=PARIS)])
    out=engine.analyze(req,provider='off',web_opt_in=False)
    assert out['grounded_or_hallucinated']=='HALLUCINATED'
    assert out['claims'][0]['suspicious_span']['text']=='New York City'
    assert out['claims'][0]['evidence']['quote']==PARIS


def test_full_engine_with_mixed_claims_and_supplied_docs():
    req=ChallengeInput(ai_answer=FALSE+' '+TRUE,retrieved_documents=[RetrievedDocument(id='D1',text=PARIS)])
    out=engine.analyze(req,provider='off',web_opt_in=False)
    assert out['grounded_or_hallucinated']=='HALLUCINATED'
    assert [x['verdict'] for x in out['claims']]==['CONTRADICTED','SUPPORTED']
    assert out['claims'][0]['suspicious_span']['text']=='New York City'


def test_no_proof_abstains_without_making_up_evidence():
    req=ChallengeInput(ai_answer=FALSE)
    out=engine.analyze(req,provider='off',web_opt_in=False)
    assert out['grounded_or_hallucinated']=='REVIEW_REQUIRED'


def test_full_engine_web_retrieval_really_used(monkeypatch):
    events=[]
    def fake_gather(*args,**kwargs):
        return ([dict(doc(PARIS,'WEB_1'),excerpt=PARIS,url='https://en.wikipedia.org/wiki/Eiffel_Tower',
                     origin='wikipedia_extract',actual_query='Where is the Eiffel Tower located?',search_language='en')],
                [{'engine':'wikipedia','status':'ok','result_count':1,'query':'Where is the Eiffel Tower located?'}])
    monkeypatch.setattr(engine,'gather',fake_gather)
    req=ChallengeInput(question='Where is the Eiffel Tower located?',ai_answer=FALSE)
    out=engine.analyze(req,provider='off',web_opt_in=True,emit=lambda stage,msg:events.append(stage))
    assert out['search_summary']['requested'] is True
    assert out['search_summary']['unique_sources']==1
    assert out['grounded_or_hallucinated']=='HALLUCINATED'
    assert out['claims'][0]['evidence']['quote']==PARIS
    assert 'search' in events and 'verification' in events


def test_supplied_only_does_not_call_web(monkeypatch):
    monkeypatch.setattr(engine,'gather',lambda *a,**k: (_ for _ in ()).throw(AssertionError('web must not run')))
    req=ChallengeInput(question='Where is the Eiffel Tower located?',ai_answer=FALSE,
                       search_mode='supplied_only',retrieved_documents=[RetrievedDocument(id='D1',text=PARIS)])
    out=engine.analyze(req,provider='off',web_opt_in=True)
    assert not out['search_summary']['requested']
    assert out['grounded_or_hallucinated']=='HALLUCINATED'


def test_source_disagreement_abstains():
    x=assess_location(FALSE,[doc(PARIS,'P'),doc('The Eiffel Tower is located in London.','L')])
    assert x['verdict']=='INSUFFICIENT_EVIDENCE'


def test_year_conflict_exact_range():
    from backend.v10.direct_evidence import assess_year
    x=assess_year('The Aurora Observatory was founded in 2008.',[doc('The Aurora Observatory was founded in 2006.')])
    assert x['verdict']=='CONTRADICTED'
    assert x['span']['text']=='2008' and x['span']['replacement']=='2006'


def test_quantity_conflict_exact_range():
    from backend.v10.direct_evidence import assess_count
    x=assess_count('The museum received 15,200 visitors in 2024.',[doc('The museum received 12,500 visitors in 2024.')])
    assert x['verdict']=='CONTRADICTED'
    assert x['span']['text']=='15,200' and x['span']['replacement']=='12,500'


def test_quantity_no_cross_year_mixing():
    from backend.v10.direct_evidence import assess_count
    assert assess_count('The museum received 15,200 visitors in 2024.',[doc('The museum received 12,500 visitors in 2023.')]) is None
