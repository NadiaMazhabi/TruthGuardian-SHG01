"""V10.6 PRO release gates: new UI, honest model readiness, full challenge contract."""
from pathlib import Path
from bs4 import BeautifulSoup
from fastapi.testclient import TestClient
from backend.api import app
from backend.v10 import engine
from backend.challenge10 import ChallengeInput, RetrievedDocument, AgentLogEntry
ROOT=Path(__file__).resolve().parents[1]

def test_simple_workflow_and_advanced_model_controls():
    dom=BeautifulSoup((ROOT/'frontend/index.html').read_text(encoding='utf8'),'html.parser')
    assert dom.select_one('#question') and dom.select_one('#answer') and dom.select_one('#analyze')
    assert dom.select_one('.advanced-controls #provider')
    assert dom.select_one('.advanced-controls #localModel')
    assert dom.select_one('.advanced-controls #searchMode')
    assert dom.select_one('.advanced-controls #searchLang') is None  # language options are separate
    assert dom.select_one('details.compact-settings #searchLang')
    assert dom.select_one('details.evidence-inputs #documents')
    assert dom.select_one('#lab #teamScenario')
    assert not dom.select_one('#investigation #teamScenario')
    assert not dom.select_one('.advanced-controls').has_attr('open')

def test_blender_fallback_reports_truthful_status():
    with TestClient(app) as c:
        r=c.get('/api/v10/avatar/status')
        assert r.status_code==200
        x=r.json()
        assert {'external_ready','renderer_ready','backend_status'}.issubset(x)
        assert x['external_ready'] is False  # no invented Blender model in the bundle
    assert (ROOT/'frontend/blender_avatar.js').exists()
    assert (ROOT/'tools/export_blender_avatar.py').exists()

def test_semantic_download_script_is_explicit_and_not_fake_weights():
    assert (ROOT/'INSTALL_AI_VERIFIERS_WINDOWS.bat').exists()
    src=(ROOT/'tools/install_optional_models.py').read_text()
    assert 'AutoModelForSequenceClassification.from_pretrained' in src
    assert 'local_files_only=True' in src
    assert 'verified_local_inference' in src
    assert not (ROOT/'models/nli_model').exists()

def test_agent_log_change_is_trace_not_classification():
    req=ChallengeInput(ai_answer='The archive was created in 2012.',agent_logs=[
        AgentLogEntry(step_id='a',action='search',output='Archive created in 2012.'),
        AgentLogEntry(step_id='b',action='revise',output='Archive created in 2022.')])
    logs=engine.inspect_agent_logs(req)
    assert logs[1]['change_from_previous']['text_changed'] is True
    assert 'NOT semantic hallucination risk' in logs[1]['change_from_previous']['note']

def test_v106_live_stream_with_supplied_evidence():
    payload={'sample':ChallengeInput(question='Where is the Eiffel Tower located?',ai_answer='The Eiffel Tower is located in New York City.',retrieved_documents=[RetrievedDocument(id='D1',text='The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France.')]).model_dump(), 'provider':'off','web_opt_in':False}
    with TestClient(app) as c:
        r=c.post('/api/v10/analyze',json=payload)
        assert r.status_code==200,r.text[:1000]
        x=r.json();assert x['grounded_or_hallucinated']=='HALLUCINATED'
        assert x['claims'][0]['suspicious_span']['text']=='New York City'
        assert x['claims'][0]['evidence']['document_id']=='D1'
        assert x['version']==app.version.rsplit('.',1)[0]


def test_installed_nli_output_is_used_in_claim_decision(monkeypatch):
    from backend.v10 import engine as e
    tested=[]
    def fake_nli(premise,hypothesis):
        tested.append((premise,hypothesis))
        return {'label':'CONTRADICTED', 'scores':{'CONTRADICTED':0.98,'SUPPORTED':0.01,'INSUFFICIENT_EVIDENCE':0.01}, 'method':'mocked real-model output'}
    monkeypatch.setattr(e,'run_nli',fake_nli)
    req=ChallengeInput(question='Did the board approve the new research protocol?',ai_answer='The board approved the new research protocol.',retrieved_documents=[RetrievedDocument(id='D1',text='The board declined to approve the proposed new research protocol.')])
    x=e.analyze(req,provider='off',web_opt_in=False)
    assert tested and x['claims'][0]['nli_selected'] is not None
    assert x['claims'][0]['verdict']=='CONTRADICTED'
    assert x['grounded_or_hallucinated']=='HALLUCINATED'
