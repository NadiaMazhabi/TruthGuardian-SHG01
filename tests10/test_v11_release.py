from backend.v10 import coverage11,response11,engine
from backend.challenge10 import RetrievedDocument
import numpy as np

def test_response_score_scope_and_bounds():
    doc='A guest may enter with a pass.'
    score=response11.predict(doc,doc,'en','supplied_documents')
    assert 0<score['probability']<1 and .5<=score['confidence']<=1
    for lang,scope in [('fa','supplied_documents'),('en','web_retrieved')]:
        assert not response11.predict(doc,doc,lang,scope)['available']

def test_coverage_preserves_actual_quote():
    doc=RetrievedDocument(id='s',text='Entry requires a badge and an invitation.')
    result=coverage11.completeness('Name both requirements.', 'Entry requires a badge.',[doc],lambda *_:None)
    assert result['status']=='coverage_unresolved' and result['quote']==doc.text
    result=coverage11.completeness('Name both requirements.',doc.text,[doc],lambda *_:None)
    assert result['status']=='explicit_requirement_covered'

def test_pair_cache_is_request_local(monkeypatch):
    calls=[]
    def infer(a,b):
        calls.append((a,b));return {'label':'SUPPORTED'}
    monkeypatch.setattr(engine,'_infer_pair',infer)
    @engine._per_analysis
    def twice():
        engine.run_nli('a','b');engine.run_nli('a','b')
    twice();twice()
    assert len(calls)==2
