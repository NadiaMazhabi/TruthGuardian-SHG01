from backend.challenge10 import ChallengeInput
from backend.v10 import engine, search, model_registry
from fastapi.testclient import TestClient
from backend.api import app

def sample(**kw):return ChallengeInput(question='Where is the Eiffel Tower?',ai_answer='The Eiffel Tower is in New York.',language='en',**kw)
def fixture(*args,**kwargs):return [{'id':'WEB_1','title':'Paris source','url':'https://example.org/paris','excerpt':'The Eiffel Tower is located in Paris, France.','origin':'test','actual_query':'Eiffel Tower','search_language':'en'}],[{'engine':'web','status':'ok','result_count':1}]
def test_search_before_judge(monkeypatch):
    monkeypatch.setattr(engine,'gather',fixture)
    monkeypatch.setattr(engine,'run_nli',lambda p,h:{'label':'CONTRADICTED','scores':{'SUPPORTED':.01,'CONTRADICTED':.98,'INSUFFICIENT_EVIDENCE':.01}})
    d=engine.analyze(sample(),provider='off',web_opt_in=True)
    assert d['assessment_scope']=='web_retrieved' and d['grounded_or_hallucinated']=='HALLUCINATED'
    assert d['claims'][0]['evidence']['document_id']=='WEB_1' and d['search_trace']
    assert d['claims'][0]['context_claim_screen']['available']
def test_supplied_docs_separate(monkeypatch):
    monkeypatch.setattr(engine,'gather',fixture)
    def mock(p,h):
        label='SUPPORTED' if 'New York' in p else 'CONTRADICTED'
        return {'label':label,'scores':{k:.98 if k==label else .01 for k in ('SUPPORTED','CONTRADICTED','INSUFFICIENT_EVIDENCE')}}
    monkeypatch.setattr(engine,'run_nli',mock)
    d=engine.analyze(sample(retrieved_documents=['The Eiffel Tower is in New York.'],search_mode='supplemental_web'),provider='off',web_opt_in=True)
    assert d['grounded_or_hallucinated']=='GROUNDED' and d['assessment_scope']=='supplied_documents'
    assert d['external_claims'][0]['verdict']=='CONTRADICTED'
def test_consent_and_documents_only(monkeypatch):
    def fail(*a,**k):raise AssertionError('unexpected web')
    monkeypatch.setattr(engine,'gather',fail)
    for req,consent in [(sample(),False),(sample(search_mode='supplied_only'),True),(sample(retrieved_documents=['Paris'],search_mode='supplied_only'),True)]:engine.analyze(req,provider='off',web_opt_in=consent)
def test_wiki_fallback_and_language(monkeypatch):
    def failed(*args):raise ConnectionError('network')
    monkeypatch.setattr(search,'ddg',failed)
    monkeypatch.setattr(search,'translate_public',lambda *a:None)
    monkeypatch.setattr(search,'wiki',lambda q,l:[{'title':'Paris','url':'https://fr.wikipedia.org/wiki/Paris','excerpt':'La tour Eiffel est à Paris.','origin':'wikipedia_extract'}])
    req=sample(search_languages=['fr']);rows,trace=search.gather(req,[{'text':req.ai_answer}], 'en',None,lambda *a:None)
    assert rows and rows[0]['search_language']=='fr' and any(t['status']=='error' for t in trace) and any(t['engine']=='wikipedia' and t['status']=='ok' for t in trace)
def test_auto_detect_and_reject_unknown_model(monkeypatch):
    monkeypatch.setattr(model_registry,'installed',lambda:False)
    monkeypatch.setattr(model_registry.OllamaClient,'models',lambda self:['qwen:actual','llama:actual'])
    assert model_registry.discover()['default_model']=='qwen:actual'
    assert model_registry.resolve('auto','auto','')[0][1]=='qwen:actual'
    assert model_registry.resolve('ollama','made-up','')[0] is None
    with TestClient(app) as c:
        assert c.get('/api/v10/models').json()['local_models'][0]['id']=='qwen:actual'
def test_empty_results_distinct_from_no_search(monkeypatch):
    monkeypatch.setattr(engine,'gather',lambda *a,**kw:([],[{'engine':'web','status':'error'}]))
    d=engine.analyze(sample(),provider='off',web_opt_in=True)
    assert d['search_trace'] and d['assessment_scope']=='no_evidence' and d['grounded_or_hallucinated']=='REVIEW_REQUIRED'
def test_no_lexical_overlap_preserves_cross_language_candidates():
    r=engine.HybridRetriever([engine.RetrievedDocument(id='D1',text='Safety has not been established.')])
    assert r.search('این دارو ایمن است')[0]['retrieval_method']=='unranked_fallback'

def test_model_auto_falls_back_to_other_detected_model(monkeypatch):
    monkeypatch.setattr(model_registry,'installed',lambda:False)
    monkeypatch.setattr(model_registry.OllamaClient,'models',lambda self:['bad','good'])
    def ask(self,model,*a,**kw):
        if model=='bad':raise RuntimeError('failed')
        return {'label':'ok'}
    monkeypatch.setattr(model_registry.OllamaClient,'ask',ask)
    client,model=model_registry.resolve('auto','auto','')[0]
    assert client.ask(model,'sys','user')=={'label':'ok'} and client.active=='ollama: good'
    assert client.errors

def test_translation_query_uses_selected_language(monkeypatch):
    monkeypatch.setattr(search,'translate_public',lambda q,src,dst:'Tour Eiffel Paris')
    monkeypatch.setattr(search,'ddg',lambda q,l:[{'title':'Paris','url':'https://example.org/fr','excerpt':'La tour Eiffel est à Paris.','origin':'search_excerpt'}]*3)
    req=sample(search_languages=['fr']);rows,trace=search.gather(req,[{'text':req.ai_answer}],'en',None,lambda *a:None)
    assert rows[0]['actual_query']=='Tour Eiffel Paris' and 'MyMemory' in trace[0]['query_method']

def test_resume_qwen_download_from_partial(tmp_path,monkeypatch):
    from tools import install_qwen_pack as pack
    import json,hashlib
    body=b'GGUF'+b'a'*100; target=tmp_path/'model.gguf';partial=tmp_path/'model.gguf.part';partial.write_bytes(body[:20]);(tmp_path/'model.gguf.part.url').write_text(json.dumps({'url':'https://example.org/model','size':len(body),'sha256':None}))
    class Response:
        headers={'Content-Range':f'bytes 20-{len(body)-1}/{len(body)}','Content-Type':'application/octet-stream'}
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def getcode(self):return 206
        def read(self,n):
            if getattr(self,'done',False):return b''
            self.done=True;return body[20:]
    def open_(req,timeout):
        assert req.get_header('Range')=='bytes=20-';return Response()
    monkeypatch.setattr(pack.urllib.request,'urlopen',open_)
    monkeypatch.setattr(pack,'model_ok',lambda p:p.read_bytes()==body)
    pack.download_checked('https://example.org/model',target,kind='Qwen GGUF',expected_size=len(body))
    assert target.read_bytes()==body and not partial.exists()

def test_response_ensemble_is_loaded_and_used():
    d=engine.analyze(sample(retrieved_documents=['The Eiffel Tower is in Paris, France.']),provider='off')
    assert d['engines']['trained_response_ensemble'] is True
    assert d['hallucination_risk']['model'].startswith('V10.1 learned response ensemble')
    assert 0 <= d['hallucination_risk']['probability'] <= 1
