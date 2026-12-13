import json, threading, time
from pathlib import Path
from fastapi.testclient import TestClient
from backend import api
from backend.v10 import engine
from backend.v10.cancellation import AnalysisCancelled, current_cancel, wrap


def test_cancel_stream_has_no_result_and_stops_worker(monkeypatch):
    entered=threading.Event(); release=threading.Event(); done=threading.Event(); result={}
    def analyze(sample, emit, **kwargs):
        emit('input','started');entered.set()
        assert release.wait(5)
        emit('models','must never be published after stop')
        raise AssertionError('cancel did not interrupt worker')
    monkeypatch.setattr(engine,'analyze',analyze)
    def send():
        try:
            with TestClient(api.app) as client:
                result['response']=client.post('/api/v10/analyze/stream',json={'run_id':'test-stop-1012','sample':{'ai_answer':'Test'}})
        finally:done.set()
    t=threading.Thread(target=send,daemon=True);t.start()
    assert entered.wait(5)
    try:
        with TestClient(api.app) as client:
            assert client.post('/api/v10/cancel/test-stop-1012').json()['status']=='cancelling'
            assert client.post('/api/v10/cancel/unknown-id').json()['status']=='not_running'
    finally:release.set()
    assert done.wait(8)
    rows=[json.loads(line) for line in result['response'].text.splitlines()]
    assert any(r['type']=='cancelled' for r in rows)
    assert not any(r['type']=='result' for r in rows)
    assert not any('must never' in r.get('message','') for r in rows)
    assert 'test-stop-1012' not in api._runs


def test_cancel_does_not_start_second_llm_request():
    e=threading.Event();calls=[]
    class Reviewer:
        def ask(self,*args,**kwargs):calls.append(1);e.set();return {}
    token=current_cancel.set(e)
    try:
        client,_=wrap((Reviewer(),'model'))
        for _ in range(2):
            try:client.ask('model','s','u')
            except AnalysisCancelled:pass
        assert calls==[1]
    finally:current_cancel.reset(token)


def test_cloud_challenger_same_model_is_not_independent(monkeypatch):
    calls=[]
    def resolve(provider,local,online):
        calls.append((provider,online));return ((object(),online),provider+': '+online)
    # inspect_claims receives the exact reviewer bundles, no remote calls.
    monkeypatch.setattr(engine,'get_llm',resolve)
    monkeypatch.setattr(engine,'inspect_claims',lambda *a,**kw: [] if kw['challenger'] is None else (_ for _ in ()).throw(AssertionError('duplicate reviewer')))
    monkeypatch.setattr(engine,'prior_review',lambda *a:None)
    from backend.challenge10 import ChallengeInput
    engine.analyze(ChallengeInput(ai_answer='The sample.'),provider='openrouter',online_model='org/a',challenger_provider='openrouter',challenger_online_model='org/a')
    assert calls==[('openrouter','org/a'),('openrouter','org/a')]


def test_startup_checklist_readonly_and_core_models(monkeypatch,capsys):
    from tools import startup_checklist as setup
    from backend.ollama import OllamaClient
    monkeypatch.setattr(OllamaClient,'models',lambda self:['test-model'])
    monkeypatch.setattr(setup,'qwen_installed',lambda:False)
    monkeypatch.setattr(setup,'config_status',lambda:{'online_ready':False})
    s=setup.probe();setup.show(s)
    output=capsys.readouterr().out
    assert s['neural'] and s['classical']
    assert 'NLI model' in output and 'OpenRouter API' in output and 'test-model' in output
    assert 'not inference verification' in output


def test_cloud_panel_and_model_lists_are_present():
    from bs4 import BeautifulSoup
    root=Path(__file__).resolve().parents[1]
    dom=BeautifulSoup((root/'frontend/index.html').read_text(encoding='utf8'),'html.parser')
    assert dom.select_one('#cloudSettings').has_attr('hidden')
    assert dom.select_one('#stopAnalysis').has_attr('disabled')
    assert dom.select_one('#findingsDone').has_attr('hidden')
    assert len(dom.select('#uiLanguage option'))==7
    assert dom.select_one('#challengerChoices')['role']=='radiogroup'


def test_short_multilingual_questions():
    assert engine.normalize_language('auto','Quelle est la capitale ?')=='fr'
    assert engine.normalize_language('auto','¿Cuál es la capital?')=='es'
    assert engine.normalize_language('auto','Welche Stadt?')=='de'
    assert engine.normalize_language('auto','پایتخت ایران؟')=='fa'
    assert engine.normalize_language('auto','한국의 수도?')=='ko'
    assert engine.normalize_language('auto','Какая столица?')=='ru'
