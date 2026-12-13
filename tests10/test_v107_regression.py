"""Release gates for the V10.6 broken UI and bypassed semantic verifier."""
import re
from pathlib import Path
from bs4 import BeautifulSoup
from backend.v10 import engine
from backend.challenge10 import ChallengeInput,RetrievedDocument
ROOT=Path(__file__).resolve().parents[1]

def test_all_literal_js_id_references_exist():
    dom=BeautifulSoup((ROOT/'frontend/index.html').read_text(encoding='utf8'),'html.parser')
    ids={n['id'] for n in dom.select('[id]')}
    refs=set(re.findall(r"\$\('([^']+)'\)",(ROOT/'frontend/v10.js').read_text(encoding='utf8')))
    assert not refs-ids,refs-ids
    assert not dom.select_one('#investigate').has_attr('disabled')
    assert dom.select_one('#loadWebExample')

def test_direct_evidence_no_longer_bypasses_nli(monkeypatch):
    seen=[]
    def infer(premise,hypothesis):
        seen.append((premise,hypothesis))
        return {'label':'CONTRADICTED','scores':{'CONTRADICTED':.95,'SUPPORTED':.02,'INSUFFICIENT_EVIDENCE':.03},'method':'controlled test NLI'}
    monkeypatch.setattr(engine,'run_nli',infer)
    req=ChallengeInput(question='Where is the Eiffel Tower located?',ai_answer='The Eiffel Tower is located in New York City.',retrieved_documents=[RetrievedDocument(id='D1',text='The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France.')])
    r=engine.analyze(req,provider='off',web_opt_in=False)
    assert seen and r['claims'][0]['nli_selected']['scores']['CONTRADICTED']==.95
    assert r['claims'][0]['suspicious_span']['text']=='New York City'
    assert r['grounded_or_hallucinated']=='HALLUCINATED'

def test_direct_and_semantic_disagreement_reported(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *args:{'label':'SUPPORTED','scores':{'CONTRADICTED':.01,'SUPPORTED':.98,'INSUFFICIENT_EVIDENCE':.01},'method':'controlled test NLI'})
    req=ChallengeInput(ai_answer='The Eiffel Tower is located in New York City.',retrieved_documents=[RetrievedDocument(id='D1',text='The Eiffel Tower is located in Paris, France.')])
    r=engine.analyze(req,provider='off',web_opt_in=False)
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED'
    assert not r['claims'][0]['suspicious_span']

def test_investigate_does_not_bypass_llm_when_direct_comparison_available(monkeypatch):
    class Reviewer:
        def ask(self,*a,**kw):return {}
    monkeypatch.setattr(engine,'get_llm',lambda *a:((Reviewer(),'test-model'),'controlled test model'))
    probes=[]
    def probe(claim,question,ranked,llm,attempts):
        probes.append(question);return []
    monkeypatch.setattr(engine,'question_first',probe)
    req=ChallengeInput(question='Where is the Eiffel Tower located?',ai_answer='The Eiffel Tower is located in New York City.',retrieved_documents=[RetrievedDocument(id='D1',text='The Eiffel Tower is located in Paris, France.')])
    r=engine.analyze(req,mode='investigate',checks=3,web_opt_in=False)
    assert probes and r['mode']=='investigate' and r['grounded_or_hallucinated']=='HALLUCINATED'

def test_ollama_host_without_scheme(monkeypatch):
    from backend.ollama import OllamaClient
    monkeypatch.setenv('OLLAMA_HOST','127.0.0.1:11434')
    assert OllamaClient().base=='http://127.0.0.1:11434'
