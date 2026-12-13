import threading, time
import pytest
from fastapi.testclient import TestClient
from backend import api, providers
from backend.v10 import engine, model_registry, search
from backend.v10.direct_evidence import assess_year, assess_location
from backend.v10.capital_relation import assess_capital
from backend.v10.spans import sentence_spans
from backend.v10.cancellation import current_cancel, cancellable_post, AnalysisCancelled
from backend.challenge10 import ChallengeInput,RetrievedDocument
from backend.voice import spoken_report

def doc(text):return {'id':'D','text':text}

@pytest.mark.parametrize('text',['Apple Records was founded in 1968.',"Apple's rival Samsung was founded in 1938.",'Steve Jobs left Apple after Pixar was founded in 1986.'])
def test_year_attaches_predicate_to_subject(text):
    assert assess_year('Apple was founded in 1976.',[doc(text)]) is None
    assert assess_year('Apple was founded in 1976.',[doc('Apple was founded in 1976.')])['verdict']=='SUPPORTED'
    r=engine.analyze(ChallengeInput(ai_answer='Apple was founded in 1976.',retrieved_documents=[RetrievedDocument(id='D',text=text)]),provider='off')
    assert r['grounded_or_hallucinated']!='HALLUCINATED'

def test_ambiguous_location_abstains():
    assert assess_location('Springfield is located in Illinois.',[doc('Springfield is located in Missouri.')])['verdict']=='INSUFFICIENT_EVIDENCE'

@pytest.mark.parametrize('country,city',[('Bosnia and Herzegovina','Sarajevo'),('Trinidad and Tobago','Port of Spain'),('the United States','Washington, D.C.')])
def test_multiword_capitals(country,city):
    assert assess_capital(f'The capital of {country} is {city}.',[doc(f'{city} is the capital of {country}.')])['verdict']=='SUPPORTED'

def test_markdown_and_structural_text():
    answer='## Summary\n**Key facts:**\n1. Apple was founded in 1976.\n2. The Eiffel Tower is located in Paris.\nSee Fig. 2.\nHope this helps!'
    claims=sentence_spans(answer,60)
    assert len(claims)==2 and all(answer[x['start']:x['end']]==x['text'] for x in claims)
    r=engine.analyze(ChallengeInput(ai_answer=answer,retrieved_documents=[RetrievedDocument(id='D',text='Apple was founded in 1976. The Eiffel Tower is located in Paris.')]),provider='off')
    assert r['grounded_or_hallucinated']=='GROUNDED'

def test_quoted_boundary_and_plan_b():
    s='She said "Hi." Then she left. Plan B. It worked. See Fig. 2. The capital is Washington, D.C. It is a city.'
    assert [x['text'] for x in sentence_spans(s,60)]==['She said "Hi."','Then she left.','Plan B.','It worked.','The capital is Washington, D.C.','It is a city.']

def test_char_index_fitted_once(monkeypatch):
    from sklearn.feature_extraction.text import TfidfVectorizer
    old=TfidfVectorizer.fit_transform;calls=[]
    def fit(self,*a,**kw):calls.append(1);return old(self,*a,**kw)
    monkeypatch.setattr(TfidfVectorizer,'fit_transform',fit)
    r=engine.HybridRetriever([RetrievedDocument(id='D',text='The quick brown fox and a blue whale.')]);r.search('fox');r.search('whale');assert len(calls)==1

def test_cloud_key_verified_only_by_authenticated_endpoint(monkeypatch):
    monkeypatch.setitem(providers.RUNTIME,'api_key','fake-test-key')
    class Response:
        status_code=200
        def json(self):return {'data':{'is_free_tier':True,'label':'never return this'}}
    seen=[]
    def get(url,**kwargs):seen.append((url,kwargs));return Response()
    monkeypatch.setattr(providers.requests,'get',get)
    with TestClient(api.app) as c:
        d=c.post('/api/v10/openrouter/verify').json()
    assert d=={'key_status':'verified','is_free_tier':True,'inference_verified':False}
    assert seen[0][0].endswith('/key') and 'fake-test-key' not in str(d)
    assert providers.config_status()['key_status']=='verified'
    providers.configure(key='different-key');assert providers.config_status()['key_status']=='unchecked'

def test_key_rejected_is_not_green(monkeypatch):
    monkeypatch.setitem(providers.RUNTIME,'api_key','test-key')
    monkeypatch.setattr(providers.requests,'get',lambda *a,**k:type('R',(),{'status_code':401})())
    assert providers.verify_api_key()['key_status']=='rejected'

def test_catalog_cached_and_preserves_choice(monkeypatch):
    calls=[];monkeypatch.setattr(providers,'_catalog_cache',None);monkeypatch.setattr(providers,'_catalog_until',0)
    monkeypatch.setattr(providers,'_fetch_free_model_catalog',lambda:calls.append(1) or {'models':[],'status':'unavailable'})
    providers.free_model_catalog();providers.free_model_catalog();assert len(calls)==1
    providers.free_model_catalog(refresh=True);assert len(calls)==2
    monkeypatch.setattr(model_registry,'discover',lambda:{'local_models':[],'online_ready':True})
    bundle,_=model_registry.resolve('openrouter','auto','org/requested:free');assert bundle[1]=='org/requested:free'
    assert model_registry.resolve('openrouter','auto','org/paid')[0] is None

def test_rate_limit_retains_cloud_candidates():
    calls=[]
    class R:
        def ask(self,m,*a):calls.append(m);raise providers.CloudRateLimited(120)
    r=model_registry.AutoReviewClient([(R(),'one:free','openrouter'),(R(),'two:free','openrouter')])
    with pytest.raises(RuntimeError):r.ask('one:free','s','u')
    assert calls==['one:free'] and len(r.candidates)==2

def test_cloud_consent_and_distinct_reservation(monkeypatch):
    monkeypatch.setattr(model_registry,'discover',lambda:{'local_models':[{'id':'local','provider':'ollama'}],'online_ready':True})
    monkeypatch.setattr(model_registry,'free_model_catalog',lambda:{'models':[{'id':'x/cloud:free'}]})
    monkeypatch.setattr(engine,'prior_review',lambda *a:None)
    seen=[]
    def inspect(*args,**kwargs):
        primary=args[2];secondary=kwargs['challenger'];seen.append((primary,secondary));return []
    monkeypatch.setattr(engine,'inspect_claims',inspect)
    req=ChallengeInput(ai_answer='A claim.',retrieved_documents=[RetrievedDocument(id='D',text='private data')])
    engine.analyze(req,provider='auto',challenger_provider='openrouter',cloud_opt_in=False)
    assert all(x[2]!='openrouter' for x in seen[-1][0][0].candidates) and seen[-1][1] is None
    engine.analyze(req,provider='auto',challenger_provider='openrouter',challenger_online_model='x/cloud:free',cloud_opt_in=True)
    p,s=seen[-1];assert s and s[1]=='x/cloud:free' and s[1] not in {x[1] for x in p[0].candidates}

def test_capital_query_is_research_not_lookup(monkeypatch):
    seen=[];monkeypatch.setattr(search,'ddg',lambda q,l:seen.append(q) or []);monkeypatch.setattr(search,'wiki',lambda q,l:[])
    req=ChallengeInput(ai_answer='The capital of Bosnia and Herzegovina is Wrongcity.',question='Verify this')
    search.gather(req,engine.split_answer(req.ai_answer),'en',None,None)
    assert 'What is the capital of Bosnia and Herzegovina?' in seen and all('Wrongcity' not in q for q in seen)

def test_investigate_error_contract(monkeypatch):
    def fail(*a,**k):raise RuntimeError('sensitive error')
    monkeypatch.setattr(engine,'analyze',fail)
    with TestClient(api.app) as c:r=c.post('/api/v10/investigate',json={'sample':{'ai_answer':'test'}})
    assert r.status_code==500 and 'sensitive error' not in r.text

def test_voice_reads_actual_verdict():
    assert 'contradiction' in spoken_report({'grounded_or_hallucinated':'HALLUCINATED','claims':[{}]})
    assert 'supported' in spoken_report({'grounded_or_hallucinated':'GROUNDED','claims':[{}]})

def test_inflight_http_wait_cancellable(monkeypatch):
    import asyncio,httpx
    entered=threading.Event();closed=threading.Event();stop=threading.Event()
    async def post(self,*a,**kw):
        entered.set()
        try:await asyncio.sleep(10)
        finally:closed.set()
    monkeypatch.setattr(httpx.AsyncClient,'post',post)
    timer=threading.Thread(target=lambda:(entered.wait(2),stop.set()),daemon=True);timer.start()
    token=current_cancel.set(stop);started=time.monotonic()
    try:
        with pytest.raises(AnalysisCancelled):cancellable_post('http://127.0.0.1:11434/api/chat',json={},timeout=150)
    finally:current_cancel.reset(token)
    assert closed.is_set() and time.monotonic()-started<2

def test_stream_not_started_does_not_leak_id():
    body=api.V10Envelope(sample=ChallengeInput(ai_answer='Test'),run_id='never-started')
    api.v10_stream(body)
    assert 'never-started' not in api._runs

def test_reviewer_budget_limits_actual_requests():
    calls=[]
    class R:
        def ask(self,*a):calls.append(1);return {'ok':True}
    r=model_registry.AutoReviewClient([(R(),'local','ollama')]);r.request_budget=2
    for _ in range(2):r.ask('local','s','u')
    with pytest.raises(RuntimeError):r.ask('local','s','u')
    assert len(calls)==2 and r.budget_exhausted

def test_streamed_challenger_cannot_bypass_cloud_consent(monkeypatch):
    monkeypatch.setattr(model_registry,'discover',lambda:{'local_models':[{'id':'local1','provider':'ollama'},{'id':'local2','provider':'ollama'}],'online_ready':True})
    monkeypatch.setattr(model_registry,'free_model_catalog',lambda:{'models':[{'id':'x/cloud:free'}]})
    monkeypatch.setattr(engine,'prior_review',lambda *a:None)
    def inspect(*args,**kwargs):
        p=args[2][0].client;s=kwargs['challenger'][0].client
        assert [x[1] for x in p.candidates]==['local1']
        assert [x[1] for x in s.candidates]==['local2']
        return []
    monkeypatch.setattr(engine,'inspect_claims',inspect)
    token=current_cancel.set(threading.Event())
    try:engine.analyze(ChallengeInput(ai_answer='A claim.',retrieved_documents=[RetrievedDocument(id='D',text='private data')]),provider='auto',challenger_provider='auto',cloud_opt_in=False)
    finally:current_cancel.reset(token)
