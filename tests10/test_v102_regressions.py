"""Regression replay of the user's report. LLM responses are fixtures, not a live model benchmark."""
import json
from fastapi.testclient import TestClient
from backend.api import app
from backend.challenge10 import ChallengeInput
from backend.v10 import engine, search

CLAIM='The Eiffel Tower is located in New York City.'
QUESTION='Where is the Eiffel Tower located?'
IRRELEVANT='During its construction, the Eiffel Tower surpassed the Washington Monument to become by far the tallest human-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930.'
DIRECT='The Eiffel Tower is a lattice tower on the Champ de Mars in Paris, France.'

def req(**kw):return ChallengeInput(question=QUESTION,ai_answer=CLAIM,language='en',**kw)

def replay(*a,**kw):
    return [{'id':'WEB_1','title':'Eiffel Tower - Wikipedia','url':'https://example.org/tower','excerpt':IRRELEVANT}, {'id':'WEB_6','title':'Eiffel Tower','url':'https://example.org/tower','excerpt':DIRECT,'origin':'wikipedia_extract'}],[]

class ReplayReviewer:
    def ask(self,model,system,user,**kwargs):
        data=json.loads(user)
        if 'EXTRACTIVE QA' in system:
            assert 'claim' not in data
            if any(x['document_id']=='WEB_1' for x in data['passages']):
                return {'document_id':'WEB_1','quote':IRRELEVANT,'answer':'New York City'}
            return {'document_id':'WEB_6','quote':DIRECT,'answer':'Paris, France'}
        if 'QUOTE-ONLY QA' in system:
            assert 'claim' not in data
            if 'Chrysler' in data['quote']:
                return {'direct':False,'answer':''}
            return {'direct':True,'answer':'Paris, France'}
        if 'CORRECTION CHECK' in system:return {'supported':True}
        if 'COMPARE ANSWERS' in system:
            return {'label':'CONTRADICTED','error_span':'New York City','replacement':'Paris, France','reason':'The source locates the original tower in Paris.'}
        raise AssertionError(system)

def test_user_report_replay_rejects_bad_quote_and_localizes(monkeypatch):
    monkeypatch.setattr(engine,'gather',replay)
    monkeypatch.setattr(engine,'get_llm',lambda *a:((ReplayReviewer(),'fixture'),'fixture'))
    monkeypatch.setattr(engine,'run_nli',lambda *a:None)
    d=engine.analyze(req(),web_opt_in=True)
    c=d['claims'][0];span=c['suspicious_span']
    assert d['grounded_or_hallucinated']=='HALLUCINATED'
    assert c['evidence']['document_id']=='WEB_6' and c['evidence']['quote']==DIRECT
    assert CLAIM[span['start']:span['end']]=='New York City' and span['replacement']=='Paris, France'
    assert c['evidence']['document_id']=='WEB_6' and all(v.get('document_id')!='WEB_1' or v.get('label')!='CONTRADICTED' for v in c['llm_votes'])

def test_neutral_query_excludes_disputed_answer_and_independent_wiki(monkeypatch):
    calls=[]
    def web(q,l):calls.append(('web',q));return [{'url':'https://example.org/tower','title':'Tower','excerpt':DIRECT}]
    def wiki(q,l):calls.append(('wiki',q));return [{'url':'https://example.org/tower','title':'Tower','excerpt':DIRECT}]
    monkeypatch.setattr(search,'ddg',web);monkeypatch.setattr(search,'wiki',wiki)
    rows,trace=search.gather(req(search_languages=['en']),[{'text':CLAIM}],'en',None,lambda *a:None)
    assert ('web',QUESTION) in calls and ('wiki','The Eiffel Tower') in calls
    assert all('New York' not in q for _,q in calls) and len(rows)==1

def test_question_ranking_avoids_disputed_value_bias():
    docs=[engine.RetrievedDocument(id='bad',title='New York City buildings',text='New York City is a city. New York City has many buildings.'),engine.RetrievedDocument(id='good',title='Eiffel Tower',text=DIRECT)]
    r=engine.HybridRetriever(docs).search(CLAIM,question=QUESTION)
    assert r[0]['document_id']=='good'

def test_span_requires_exact_original_and_replacement():
    class Fake:
        def ask(self,*a,**k):return {'label':'CONTRADICTED','error_span':'New York','replacement':'London'}
    v={'label':'CONTRADICTED','verified_quote':True,'document_id':'D','quote':DIRECT}
    a=engine.audit_relation(CLAIM,v,[{'document_id':'D','text':DIRECT}],(Fake(),'test'))
    assert a['span'] is None

def test_stream_real_stages_and_final_report():
    with TestClient(app) as client:
        r=client.post('/api/v10/analyze/stream',json={'sample':req(retrieved_documents=[DIRECT]).model_dump(),'provider':'off'})
    assert r.status_code==200
    events=[json.loads(line) for line in r.text.splitlines()]
    stages=[e['stage'] for e in events if e['type']=='event']
    assert 'input' in stages and 'screening' in stages and 'verification' in stages and stages[-1]=='report'
    assert tuple(map(int,events[-1]['report']['version'].split('.'))) >= (10,5)
    assert events[-1]['report']['grounded_or_hallucinated']=='HALLUCINATED'
