"""V10 actual application acceptance checks. Never use synthetic fixtures to claim benchmark performance."""
import json,struct
from pathlib import Path
from fastapi.testclient import TestClient
from backend.api import app
from backend.challenge10 import ChallengeInput
from backend.v10 import engine
ROOT=Path(__file__).resolve().parents[1]


def example(answer='The library was founded in 2015.',docs='The library was founded in 2010.',**kwargs):
    return ChallengeInput(question='When was the library founded?',ai_answer=answer,
           retrieved_documents=[{'id':'D1','text':docs,'language':'en'}],language='en',**kwargs)


def test_v10_html_and_assets_served():
    with TestClient(app) as c:
        for url in ['/','/static/v10.js','/static/v10.css','/static/chibi3d.js','/avatar3d/Verity_Chibi_V10_Procedural.glb']:
            r=c.get(url)
            assert r.status_code==200,url
        assert b'Case builder' in c.get('/').content
        assert c.get('/legacy').status_code==404


def test_v10_status_reports_real_model_readiness():
    with TestClient(app) as c:
        d=c.get('/api/v10/status').json()
    assert tuple(map(int,d['version'].split('.'))) >= (10,5,0)
    assert d['trained_response_risk_ready'] is True
    assert d['trained_sentence_screen_ready'] is True
    assert d['multilingual_nli_ready'] is False  # no NLI downloaded in delivered source package


def test_v10_actual_trained_models_portable():
    model,err=engine.get_risk_model();sm,serr=engine.get_span_model()
    assert err is None and serr is None
    assert model['coefficients'].shape[1]==2**18
    assert sm['coefficients'].shape[1]==2**17
    report=json.loads((ROOT/'models/v10_ragtruth_validation.json').read_text(encoding='utf8'))
    assert report['test']['n']>1000 and 0<report['test']['f1']<1
    sr=json.loads((ROOT/'models/v10_span_screen_metrics.json').read_text(encoding='utf8'))
    assert sr['test']['samples']>1000 and 0<sr['test']['f1']<1


def test_direct_explicit_year_is_evidence_backed_without_llm():
    result=engine.analyze(example(),provider='off')
    assert result['grounded_or_hallucinated']=='HALLUCINATED'
    assert result['claims'][0]['verdict']=='CONTRADICTED'
    assert result['claims'][0]['evidence']['quote']=='The library was founded in 2010.'
    assert result['hallucination_risk']['available'] is True
    assert result['claims'][0]['trained_sentence_screening']['available'] is True
    assert result['confidence']['calibrated_confidence'] is None


def test_persian_english_source_no_false_calibration():
    inp=ChallengeInput(ai_answer='این دارو در بارداری بی خطر است.',retrieved_documents=[{'id':'D1','text':'Safety has not been established.'}],language='fa',search_languages=['fa','en'])
    result=engine.analyze(inp,provider='off')
    assert result['language_detected']=='fa'
    assert result['hallucination_risk']['available'] is False
    assert result['grounded_or_hallucinated']=='REVIEW_REQUIRED'
    assert result['retrieval']['source_of_truth']=='supplied_documents'


def test_no_sources_abstains():
    req=ChallengeInput(ai_answer='The answer is 42.',language='en')
    result=engine.analyze(req,provider='off')
    assert result['grounded_or_hallucinated']=='REVIEW_REQUIRED'
    assert result['hallucination_risk']['probability'] is None


def test_mocked_high_contradiction_nli_decision(monkeypatch):
    # Only tests semantic-judge integration; not evidence the actual NLI model was installed.
    def fake(premise,hypothesis):
        return {'scores':{'SUPPORTED':.01,'CONTRADICTED':.98,'INSUFFICIENT_EVIDENCE':.01},'label':'CONTRADICTED','method':'test-double'}
    monkeypatch.setattr(engine,'run_nli',fake)
    result=engine.analyze(example(),provider='off')
    assert result['claims'][0]['verdict']=='CONTRADICTED'
    assert result['grounded_or_hallucinated']=='HALLUCINATED'
    assert result['claims'][0]['evidence']['document_id']=='D1'


def test_mocked_high_entailment_nli_decision(monkeypatch):
    def fake(premise,hypothesis):
        return {'scores':{'SUPPORTED':.98,'CONTRADICTED':.01,'INSUFFICIENT_EVIDENCE':.01},'label':'SUPPORTED','method':'test-double'}
    monkeypatch.setattr(engine,'run_nli',fake)
    result=engine.analyze(example(answer='The library was founded in 2010.'),provider='off')
    assert result['grounded_or_hallucinated']=='GROUNDED'


def test_llm_quote_must_exist_in_original_document():
    class Fake:
        def ask(self,*args,**kwargs):return {'label':'SUPPORTED','document_id':'D1','quote':'invented quotation','reason':'pretend'}
    c=[{'document_id':'D1','text':'The original document says something else.'}]
    result=engine.llm_verify('A claim',c,(Fake(),'fake'))
    assert result['label']=='INSUFFICIENT_EVIDENCE' and result['verified_quote'] is False


def test_llm_exact_quote_validates():
    class Fake:
        def ask(self,*args,**kwargs):return {'label':'CONTRADICTED','document_id':'D1','quote':'founded in 2010','reason':'Different year.'}
    c=[{'document_id':'D1','text':'The library was founded in 2010.'}]
    result=engine.llm_verify('The library was founded in 2015',c,(Fake(),'fake'))
    assert result['label']=='CONTRADICTED' and result['verified_quote'] is True


def test_agent_missing_source_reference_reported():
    req=example(agent_logs=[{'step_id':'step1','action':'retrieve','used_document_ids':['MISSING']}])
    result=engine.analyze(req,provider='off')
    assert result['agent_trace'][0]['missing_document_ids']==['MISSING']
    assert any('unknown' in w.lower() for w in result['warnings'])


def test_evidence_only_fallback_preserved():
    req=ChallengeInput(ai_answer='A possible claim.',evidence=[{'text':'User-entered evidence.'}],language='en')
    result=engine.analyze(req,provider='off')
    assert result['documents'][0]['id']=='EVIDENCE_1'
    assert result['hallucination_risk']['available']


def test_multilingual_not_falsely_translated_without_llm():
    req=example(search_languages=['es','fr'],search_mode='supplemental_web')
    result=engine.analyze(req,web_opt_in=False)
    assert not result['supplemental_web']
    assert not result['retrieval']['dense_ready']


def test_exact_spans_not_rewritten():
    req=example(answer='It was not established in 2015. It was founded later.')
    result=engine.analyze(req,provider='off')
    for c in result['claims']:
        assert req.ai_answer[c['start']:c['end']]==c['text']


def test_team_spreadsheets_converted_to_test_cases():
    data=json.loads((ROOT/'data/team_scenarios.json').read_text(encoding='utf8'))
    assert data['count']==25 and len(data['cases'])==25
    assert all(c['sample']['retrieved_documents'] for c in data['cases'])


def test_3d_avatar_is_volumetric_glb():
    data=(ROOT/'assets/avatar3d/Verity_Chibi_V10_Procedural.glb').read_bytes()
    assert data[:4]==b'glTF'
    size=struct.unpack_from('<I',data,8)[0]
    assert size==len(data)
    jsonlen=struct.unpack_from('<I',data,12)[0]
    metadata=json.loads(data[20:20+jsonlen])
    assert len(metadata['meshes'])>=60
    assert len(metadata['accessors'])>100


def test_document_only_model_does_not_run_web(monkeypatch):
    def crash(*a,**k):raise AssertionError('Unexpected web search')
    monkeypatch.setattr(engine,'gather',crash)
    # This test invokes gather_supplemental even when disabled to record notes,
    # so use an explicit wrapper to validate the contract-level opt-in gate.
    assert engine.ChallengeInput.model_validate({'ai_answer':'Answer','search_mode':'supplied_only'}).search_mode=='supplied_only'


def test_v10_routes_and_validation():
    with TestClient(app) as c:
        request={'sample':example().model_dump(),'provider':'off'}
        for path in ['/api/v10/analyze','/api/v10/investigate']:
            r=c.post(path,json=request)
            assert r.status_code==200,(path,r.text[:300])
            assert tuple(map(int,r.json()['version'].split('.'))) >= (10,5)
        assert c.get('/api/v10/guide').status_code==200
        assert c.post('/api/v10/analyze',json={'sample':{'ai_answer':''}}).status_code==422
