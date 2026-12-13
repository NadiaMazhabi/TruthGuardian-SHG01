import json, threading
from pathlib import Path
from fastapi.testclient import TestClient
from backend import providers,api
from backend.v10 import model_registry as registry,engine,search
from backend.v10.cancellation import current_cancel,AnalysisCancelled
from backend.v10.text_robustness import exact_slice
from backend.v10.spans import sentence_spans
from backend.challenge10 import ChallengeInput
from backend.ollama import context_length
from tools import startup_checklist as setup


def test_four_fallback_attempts_and_sticky_success():
    seen=[]
    class R:
        def ask(self,model,*args):
            seen.append(model)
            if model!='four':raise RuntimeError('failed')
            return {'ok':True}
    r=R();client=registry.AutoReviewClient([(r,n,'ollama') for n in ('one','two','three','four','five')])
    assert client.ask('one','s','u')=={'ok':True}
    assert seen==['one','two','three','four']
    assert client.ask('one','s','u')=={'ok':True} and seen[-1]=='four'
    assert len(client.errors)==3


def test_cancel_never_starts_another_fallback():
    e=threading.Event();calls=[]
    class R:
        def ask(self,*a):calls.append(1);e.set();raise RuntimeError()
    t=current_cancel.set(e)
    try:
        try:registry.AutoReviewClient([(R(),str(i),'ollama') for i in range(4)]).ask('0','s','u')
        except AnalysisCancelled:pass
        else:raise AssertionError('cancel not propagated')
        assert calls==[1]
    finally:current_cancel.reset(t)


def test_builtin_missing_falls_back_to_local_not_cloud(monkeypatch):
    monkeypatch.setattr(registry,'discover',lambda:{'local_models':[{'id':'llama','provider':'ollama'}],'online_ready':True})
    monkeypatch.setattr(registry,'free_model_catalog',lambda:(_ for _ in ()).throw(AssertionError('cloud requested from local mode')))
    bundle,status=registry.resolve('builtin','auto','openrouter/free')
    assert bundle[1]=='llama' and 'ollama' in status


def test_free_catalog_filters_paid_and_non_chat(monkeypatch):
    def item(id,prompt,completion,output=['text']):
        return {'id':id,'name':id,'context_length':8192,'pricing':{'prompt':prompt,'completion':completion},'architecture':{'input_modalities':['text'],'output_modalities':output}}
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'data':[item('org/free:free','0','0'),item('org/paid:free','0','.01'),item('org/paid','0','0'),item('org/embed:free','0','0',['embeddings']),item('org/unknown:free','unknown','0')]}
    monkeypatch.setattr(providers.requests,'get',lambda url,**kw:Response())
    with TestClient(api.app) as c:
        d=c.get('/api/v10/free-models').json()
    assert d['status']=='ready' and [m['id'] for m in d['models']]==['org/free:free']


def test_cloud_fallback_free_only(monkeypatch):
    monkeypatch.setattr(registry,'discover',lambda:{'local_models':[],'online_ready':True})
    monkeypatch.setattr(registry,'free_model_catalog',lambda:{'models':[{'id':'x/a:free'},{'id':'x/b:free'},{'id':'x/c:free'}]})
    bundle,_=registry.resolve('openrouter','auto','x/paid')
    assert bundle is None  # Explicit paid IDs are rejected, not silently replaced.
    bundle,_=registry.resolve('openrouter','auto','x/a:free')
    assert [x[1] for x in bundle[0].candidates]==['x/a:free','x/b:free','x/c:free','openrouter/free']


def test_context_config(monkeypatch):
    monkeypatch.delenv('TG_OLLAMA_CONTEXT',raising=False);assert context_length()==8192
    monkeypatch.setenv('TG_OLLAMA_CONTEXT','16384');assert context_length()==16384
    monkeypatch.setenv('TG_OLLAMA_CONTEXT','oops');assert context_length()==8192
    monkeypatch.setenv('TG_OLLAMA_CONTEXT','999999');assert context_length()==65536


def test_case_offsets_and_short_sentences():
    assert exact_slice('us and US','US')==(7,9,'US')
    text='Dr. Park works at NASA. No. It is not true. The number is 3.14.'
    spans=sentence_spans(text,60)
    assert [s['text'] for s in spans]==['Dr. Park works at NASA.','No.','It is not true.','The number is 3.14.']
    assert all(text[s['start']:s['end']]==s['text'] for s in spans)
    assert len(engine.split_answer(' '.join(f'Fact number {i}.' for i in range(40))))==40


def test_install_all_skips_ready_continues_after_failure(monkeypatch):
    monkeypatch.setattr(setup,'probe',lambda:{'nli':True,'embedding':False,'common':True,'qwen':False,'viewer':True,'research':False})
    called=[]
    monkeypatch.setattr(setup,'install',lambda choice,s:called.append(choice) or choice!='2')
    monkeypatch.setattr(setup,'run',lambda args:called.append(args) or True)
    assert not setup.install_all()
    assert called[:3]==['2','3','6'] and called[-1][-1]=='--strict'


def test_speech_no_disk_and_opt_in(monkeypatch):
    monkeypatch.setattr(api,'generate_mp3',lambda *a:(b'ID3-audio',None))
    with TestClient(api.app) as c:
        assert c.post('/api/speech',json={'report':{}}).status_code==403
        r=c.post('/api/speech',json={'report':{},'online_voice_opt_in':True})
        assert r.content==b'ID3-audio' and 'no-store' in r.headers['Cache-Control']


def test_model_path_override(monkeypatch,tmp_path):
    monkeypatch.setenv('TG_NLI_PATH',str(tmp_path));assert engine.semantic_model_path('nli_model')==tmp_path
    with TestClient(api.app) as c:
        d=c.get('/api/v10/status').json()
    assert d['nli_path']==str(tmp_path) and not d['multilingual_nli_ready'] and d['multilingual_nli_note']


def test_all_claims_prioritized_neutral_search(monkeypatch):
    queries=[]
    def fetch(q,l):
        queries.append(q);return [{'title':q,'url':'https://example.org','excerpt':'Unique evidence '+q,'origin':'test'}]
    monkeypatch.setattr(search,'ddg',fetch);monkeypatch.setattr(search,'wiki',lambda *a:[])
    answer=' '.join(f'Entity{i} is located in Example.' for i in range(35))
    req=ChallengeInput(question='Verify these claims',ai_answer=answer,language='en')
    plans={};docs,trace=search.gather(req,engine.split_answer(answer),'en',None,None,plans=plans)
    assert len(plans)==35 and all(any(f'Entity{i} facts'==q for q in queries) for i in range(35))
    assert len(docs)>=35


def test_capital_needs_source_not_memory(monkeypatch):
    monkeypatch.setattr(search,'ddg',lambda *a:[]);monkeypatch.setattr(search,'wiki',lambda *a:[])
    r=engine.analyze(ChallengeInput(question='Capital of Iran?',ai_answer='The capital of Iran is Tehran.',language='en'),provider='off',web_opt_in=True)
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED' and r['search_summary']['requested']


def test_derivative_plan_reused(monkeypatch):
    calls=[]
    class R:
        def ask(self,m,system,user,**kw):
            calls.append(system)
            if 'alternative fact-check' in system:return {'questions':['Which gas is released?','What is the gas produced?']}
            if 'Correct only spelling' in system:return {'query':'What gas does photosynthesis release?'}
            return {}
    req=ChallengeInput(question='What gas does photosynthesis release?',ai_answer='Photosynthesis releases nitrogen.',language='en')
    monkeypatch.setattr(search,'ddg',lambda *a:[]);monkeypatch.setattr(search,'wiki',lambda *a:[])
    plans={};search.gather(req,engine.split_answer(req.ai_answer),'en',(R(),'r'),lambda *a:None,3,True,plans=plans)
    assert len(plans[req.ai_answer]['probes'])==3
    engine.inspect_claims(req,engine.HybridRetriever([]),(R(),'r'),3,'en',plans=plans)
    assert len([x for x in calls if 'alternative fact-check' in x])==1
