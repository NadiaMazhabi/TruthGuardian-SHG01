from backend.v10 import engine, search
from backend.v10.text_robustness import canonical,search_form,exact_slice,character_rank,reformulate_question
from backend.v10.direct_evidence import assess_location
from backend.challenge10 import ChallengeInput,RetrievedDocument
import json

def test_directional_names_and_level():
    docs=[{'id':'D1','text':'Canada is the second largest country in the world, located in North America. It has a population of 34 million, a capital of Ottawa, and a currency of Canadian Dollar.'}, {'id':'D2','text':'Canada is located in the northern part of North America.'}, {'id':'D3','text':'Canada is a country in North America.'}]
    for text in ('Canada is located in Africa.','canada is located in africa.'):
        r=assess_location(text,docs);assert r['verdict']=='CONTRADICTED';assert r['span']['replacement']=='North America';assert text[r['span']['start']:r['span']['end']]==r['span']['text']
    assert assess_location('Canada is located in North America.',docs)['verdict']=='SUPPORTED'
    assert assess_location('Canada is located in Africa.',docs+[{'id':'D4','text':'Canada is a country in Africa.'}])['verdict']=='INSUFFICIENT_EVIDENCE'

def test_case_and_unicode():
    assert canonical('كتاب يک')==canonical('کتاب یک')
    assert exact_slice('saveh is the capital.', 'Saveh')==(0,5,'saveh')
    assert exact_slice('Test test','TEST') is None
    assert search_form('kpop groups')=='K-pop groups'
    assert search_form('K POP groups')=='K-pop groups'

def test_char_retrieval_typo():
    assert character_rank('penicilin discovery',['The cartoon series was released in 2020.','Penicillin discovery and Alexander Fleming.'],2)[0]==1
    r=engine.HybridRetriever([RetrievedDocument(id='D1',text='The cartoon series was released in 2020.'),RetrievedDocument(id='D2',text='Penicillin discovery and Alexander Fleming.')]); assert r.search('penicilin',limit=1)[0]['document_id']=='D2'

def test_original_and_normalized_search(monkeypatch):
    queries=[]
    def web(q,lang):queries.append(q);return []
    monkeypatch.setattr(search,'ddg',web);monkeypatch.setattr(search,'wiki',web)
    req=ChallengeInput(question='the most famous kpop group?',ai_answer='BTS',language='en')
    search.gather(req,[{'text':'BTS'}],'en',None,None)
    assert 'the most famous kpop group?' in queries and 'the most famous K-pop group?' in queries
    assert req.ai_answer=='BTS'

def test_rewrite_is_candidate_only():
    class R:
        def ask(self,*a,**k):return {'query':'Who discovered penicillin?'}
    assert reformulate_question('Who discoverd penicilin?',(R(),'fixture'))=='Who discovered penicillin?'
    assert reformulate_question('Who discovered penicillin in 1950?',(R(),'fixture')) is None

def test_failed_load_cache_changes_when_install_finishes(monkeypatch,tmp_path):
    monkeypatch.setattr(engine,'ROOT',tmp_path);stamps=[]
    def load(stamp):stamps.append(stamp);return None if stamp[1]==('missing',) else 'model', None
    monkeypatch.setattr(engine,'_get_nli_cached',load)
    assert engine.get_nli()[0] is None
    p=tmp_path/'models/nli_model';p.mkdir(parents=True);(p/'config.json').write_text('{}')
    assert engine.get_nli()[0]=='model';assert stamps[0]!=stamps[1]

def test_non_geographical_llm_case_localization():
    from backend.v10.independent_qa import question_first
    quote='Photosynthesis releases oxygen.'
    class R:
        def ask(self,model,system,user,**kw):
            if 'EXTRACTIVE QA' in system:return {'document_id':'D','quote':quote,'answer':'oxygen'}
            if 'QUOTE-ONLY QA' in system:return {'direct':True,'answer':'oxygen'}
            if 'COMPARE ANSWERS' in system:return {'label':'CONTRADICTED','error_span':'Nitrogen','replacement':'OXYGEN','reason':'Different released gas'}
            if 'CORRECTION CHECK' in system:return {'supported':True}
            return {}
    answer='photosynthesis releases nitrogen.'
    r=question_first(answer,'What gas does photosynthesis release?',[{'document_id':'D','text':quote}],(R(),'controlled'))[-1]
    assert r['label']=='CONTRADICTED';span=r['relation_audit']['span'];assert span['text']=='nitrogen' and span['replacement']=='oxygen'

def test_nli_error_is_exposed(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda *a:(_ for _ in ()).throw(RuntimeError('fixture runtime issue')))
    r=engine.analyze(ChallengeInput(ai_answer='Photosynthesis releases nitrogen.',language='en',retrieved_documents=['Photosynthesis releases oxygen.']),provider='off')
    assert r['engines']['nli_inference_errors']==['RuntimeError: fixture runtime issue']
    assert r['evidence_risk']['probability'] is None

def test_short_answer_uses_question_language(monkeypatch):
    r=engine.analyze(ChallengeInput(question='the most famous K-pop group?',ai_answer='BTS',retrieved_documents=['BTS is described as a popular K-pop group.']),provider='off')
    assert r['language_detected']=='en'
    assert any('Ranking or popularity' in w for w in r['warnings'])
    assert r['evidence_risk']['probability'] is None

def test_llm_quote_case_alignment():
    class R:
        def ask(self,*a,**kw):return {'label':'CONTRADICTED','document_id':'D','quote':'photosynthesis releases oxygen.','reason':'gas mismatch'}
    row={'document_id':'D','text':'Photosynthesis releases oxygen.'}
    r=engine.llm_verify('Photosynthesis releases nitrogen.',[row],(R(),'fixture'))
    assert r['verified_quote'] and r['quote']==row['text']
