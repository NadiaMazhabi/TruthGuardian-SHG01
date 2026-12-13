"""Regression tests for the silent web-search skip in V10.3.
Network responses and NLI votes are mocked, not evidence of live search reliability.
"""
from fastapi.testclient import TestClient
from backend.api import app
from backend.challenge10 import ChallengeInput
from backend.v10 import engine

def test_auto_with_supplied_document_still_searches(monkeypatch):
    calls=[]
    def fake_gather(*args,**kw):
        calls.append(args)
        return ([{'id':'WEB_1','title':'Direct Paris source','url':'https://example.org/paris',
                  'excerpt':'The Eiffel Tower stands in Paris, France.','origin':'test'}],
                [{'engine':'web','status':'ok','result_count':1,'query':'Where is the Eiffel Tower?'}])
    monkeypatch.setattr(engine,'gather',fake_gather)
    monkeypatch.setattr(engine,'run_nli',lambda p,h:{'label':'SUPPORTED' if 'New York' in p else 'CONTRADICTED',
                   'scores':{'SUPPORTED':.95,'CONTRADICTED':.04,'INSUFFICIENT_EVIDENCE':.01}})
    case=ChallengeInput(question='Where is the Eiffel Tower?',ai_answer='The Eiffel Tower is in New York.',
                        retrieved_documents=['The Eiffel Tower is in New York.'],search_mode='auto',language='en')
    result=engine.analyze(case,provider='off',web_opt_in=True)
    assert len(calls)==1
    assert result['search_summary']['requested'] is True and result['search_summary']['status']=='results'
    assert result['search_summary']['unique_sources']==1
    assert result['assessment_scope']=='supplied_documents'
    assert result['grounded_or_hallucinated']=='GROUNDED'  # competition docs take precedence
    assert result['external_claims'][0]['verdict']=='CONTRADICTED'  # web separate

def test_auto_with_example_has_search_trace_via_api(monkeypatch):
    monkeypatch.setattr(engine,'gather',lambda *a,**kw:(
       [{'id':'WEB_1','title':'Paris','url':'https://example.org','excerpt':'Eiffel Tower is in Paris, France.'}],
       [{'engine':'web','status':'ok','query':'Eiffel Tower','result_count':1}]))
    with TestClient(app) as client:
        r=client.post('/api/v10/analyze',json={'provider':'off','web_opt_in':True,'sample':{
            'question':'Where is the Eiffel Tower located?',
            'ai_answer':'The Eiffel Tower is located in New York City.',
            'retrieved_documents':[{'id':'D1','text':'The Eiffel Tower is in Paris, France.'}],
            'search_mode':'auto'}})
    assert r.status_code==200
    assert r.json()['search_summary']['requested'] is True
    assert r.json()['search_trace'] and r.json()['supplemental_web']

def test_supplied_only_and_without_consent_skip(monkeypatch):
    def no(*a,**kw):raise AssertionError('search should not run')
    monkeypatch.setattr(engine,'gather',no)
    base={'question':'Where is the Eiffel Tower?','ai_answer':'The Eiffel Tower is in New York.', 'retrieved_documents':['Paris France']}
    a=engine.analyze(ChallengeInput(**base,search_mode='supplied_only'),provider='off',web_opt_in=True)
    b=engine.analyze(ChallengeInput(**base,search_mode='auto'),provider='off',web_opt_in=False)
    assert a['search_summary']['status']=='disabled' and 'Supplied-documents-only' in a['search_summary']['skip_reason']
    assert b['search_summary']['status']=='disabled' and 'consent' in b['search_summary']['skip_reason']

def test_provider_error_is_visible_not_silent(monkeypatch):
    monkeypatch.setattr(engine,'gather',lambda *a,**kw:([],[{'engine':'web','status':'error','error':'Timeout'}]))
    result=engine.analyze(ChallengeInput(question='Question',ai_answer='Some test claim.'),provider='off',web_opt_in=True)
    assert result['search_summary']['status']=='error'
    assert result['search_summary']['provider_errors']==1 and result['search_trace']
    assert any('no usable excerpts' in x for x in result['warnings'])

def test_ui_defaults_enable_web_and_new_scope_copy():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    html=(root/'frontend/index.html').read_text(encoding='utf8')
    js=(root/'frontend/v10.js').read_text(encoding='utf8')
    assert 'Auto · web search + separate document verdict' in html
    assert 'id="webConsent" checked' in html
    assert "['auto','supplemental_web'].includes(caseObj.search_mode)" in js
