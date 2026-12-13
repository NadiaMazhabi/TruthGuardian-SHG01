"""Regressions from the V10.17 audit; network/semantic judge stubs where noted."""
import hashlib,pytest
from backend.challenge10 import ChallengeInput,RetrievedDocument
from backend.v10 import engine
from backend.v10.evidence_guard import eligibility,check_vote
from backend.v10.windowed import relevant_context
from backend.v10.atomic import candidates
from backend.v10 import window_neural
from backend import providers

def run(answer,docs=(),question='',**kw):
    return engine.analyze(ChallengeInput(question=question,ai_answer=answer,retrieved_documents=list(docs),language='en',**kw),provider='off',web_opt_in=False)

def test_false_heading_not_silently_discarded():
    r=run('## The capital of Turkey is Istanbul.\nAnkara is the capital of Turkey.', ['Ankara is the capital of Turkey.'])
    assert r['grounded_or_hallucinated']=='HALLUCINATED' and len(r['claims'])==2
    assert r['claims'][0]['suspicious_span']['text']=='Istanbul'

@pytest.mark.parametrize('source',['Apple was founded in 1977 is a false statement.','Apple was founded in 1977, not 1976, according to a false report.','Apple was founded in 1977 according to a disputed report.'])
def test_false_or_qualified_year(source):
    r=run('Apple was founded in 1976.',[source]);assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED'

def test_past_location_is_not_present():
    r=run('The company headquarters is located in Paris.',['The company headquarters was located in London.']);assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED'

def test_unrelated_predicate_nli_fault(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a:{'label':'CONTRADICTED','scores':{'CONTRADICTED':.99,'SUPPORTED':.005,'INSUFFICIENT_EVIDENCE':.005}})
    r=run('Photosynthesis occurs in chloroplasts, where chlorophyll absorbs sunlight.',['Chlorophyll is a class of green tetrapyrrole pigments essential for photosynthesis.'])
    assert r['claims'][0]['verdict']=='INSUFFICIENT_EVIDENCE' and r['claims'][0]['nli'][0]['relation_eligible'] is False
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED'

def test_wrong_polarity_rejected():
    r=check_vote('The capital of Turkey is Istanbul.',{'label':'SUPPORTED','verified_quote':True,'document_id':'D1','quote':'Ankara is the capital of Turkey.'},[{'id':'D1:P1','document_id':'D1','text':'Ankara is the capital of Turkey.','language':'en'}],language='en');assert r['label']=='INSUFFICIENT_EVIDENCE'

def test_orphan_reference_cannot_resolve():
    r=run('The capital of Turkey is Istanbul.',evidence=[{'document_id':'ABSENT','quote':'Istanbul is the capital of Turkey.'}]);assert not r['documents'] and r['grounded_or_hallucinated']=='REVIEW_REQUIRED'

def test_exact_original_citation_offsets():
    text='  Apple was   founded\nin 1976.  '
    r=run('Apple was founded in 1976.',[text]);e=r['claims'][0]['evidence'];assert e and text[e['source_start']:e['source_end']]==e['quote'];assert e['document_sha256']==hashlib.sha256(text.encode()).hexdigest()

def test_long_context_tail_retrieved():
    prefix='Unrelated background data. '*700
    a=relevant_context('Photosynthesis releases oxygen.',prefix+'Photosynthesis releases oxygen.');b=relevant_context('Photosynthesis releases oxygen.',prefix+'Photosynthesis releases nitrogen.');assert 'releases oxygen' in a and 'releases nitrogen' in b and a!=b

def test_compound_claim_exact_offsets_and_context():
    text='Photosynthesis is a process. It occurs in the mitochondria of plant cells, where chlorophyll absorbs sunlight. During this process, plants consume carbon dioxide and water to produce glucose and release nitrogen into the atmosphere.'
    rows=candidates(text,'What is photosynthesis?');assert len(rows)==5
    assert all(text[r['start']:r['end']]==r['text'] for r in rows)
    assert rows[1]['statement'].startswith('Photosynthesis occurs') and 'chlorophyll' not in rows[1]['text']
    assert rows[-1]['statement']=='plants release nitrogen into the atmosphere.'
    assert 'carbon dioxide and water' in rows[-2]['text']

def test_bosnia_not_split_and_dc_not_split():
    assert len(candidates('The capital of Bosnia and Herzegovina is Sarajevo.'))==1
    assert len(candidates('Washington, D.C. is the capital of the United States.'))==1

def test_total_coverage_explicit(monkeypatch):
    r=run(' '.join('The capital of Turkey is Ankara.' for _ in range(61)),['Ankara is the capital of Turkey.']);assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED' and r['coverage']['candidate_claims']==61 and r['factual_support']['total_count']==61

def test_clearing_api_key_disables_env_fallback(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY','dummy-credential');monkeypatch.setattr(providers,'RUNTIME',{'api_key':'','online_model':'openrouter/free','key_status':'unchecked','key_verified_at':0})
    assert providers.current_api_key()=='dummy-credential';providers.configure(key='');assert not providers.current_api_key() and not providers.config_status()['online_ready']

def test_windowed_neural_real_weight_inference():
    r=window_neural.predict('The plant releases oxygen.','The plant releases oxygen.','en');assert r['available'] and r['research_only'] and sum(r['probabilities'].values())==pytest.approx(1)
    assert not bool(window_neural.load()['enabled'][0])

def test_explicit_resource_budget():
    with pytest.raises(ValueError,match='analysis budget'):ChallengeInput(ai_answer='x',retrieved_documents=[RetrievedDocument(id=str(i),text='a'*100000) for i in range(21)])

def test_unverified_llm_replacement_not_struck(monkeypatch):
    from backend.v10.engine import HybridRetriever
    req=ChallengeInput(question='What did the study report?',ai_answer='The study reported a statistically significant improvement in reading scores.',retrieved_documents=['The study reported no statistically significant improvement in reading scores.'],language='en')
    # Use actual retriever and semantic path; deliberately inject a bad span.
    monkeypatch.setattr(engine,'probing_questions',lambda *a:['What did the study report?'])
    monkeypatch.setattr(engine,'question_first',lambda *a,**k:[{'label':'CONTRADICTED','verified_quote':True,'document_id':'D1','quote':'The study reported no statistically significant improvement in reading scores.','relation_audit':{'span':{'start':59,'end':73,'text':'reading scores','replacement':'no'}}}])
    monkeypatch.setattr(engine,'run_nli',lambda *a:None)
    # The test directly exercises the actual claim inspection, without a provider.
    rows=engine.inspect_claims(req,HybridRetriever(req.retrieved_documents),(object(),'fixture'),lang='en')
    assert rows[0]['verdict']=='CONTRADICTED' and rows[0]['suspicious_span'] is None
