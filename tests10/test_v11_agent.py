from backend.challenge10 import ChallengeInput
from backend.v10 import engine

def test_agent_step_scored_only_against_its_cited_document(monkeypatch):
    docs=[{'id':'A','text':'There are blue chairs.'},{'id':'B','text':'There are red chairs.'}]
    pairs=[]
    def record(a,b):
        pairs.append((a,b))
        return {'label':'SUPPORTED','scores':{'SUPPORTED':.95,'CONTRADICTED':.02,'INSUFFICIENT_EVIDENCE':.03}}
    monkeypatch.setattr(engine,'run_nli',record)
    sample=ChallengeInput(question='What colour?',ai_answer='There are blue chairs.',retrieved_documents=docs,
        agent_logs=[{'used_document_ids':['B'],'output':'The chairs are red.'},{'used_document_ids':['missing'],'output':'No source.'}])
    out=engine.analyze(sample,provider='off')
    assert out['agent_trace'][0]['cited_step_nli']['label']=='SUPPORTED'
    assert ('There are red chairs.','The chairs are red.') in pairs
    assert 'cited_step_nli' not in out['agent_trace'][1]
