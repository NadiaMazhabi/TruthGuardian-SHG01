import json
from backend.v10.independent_qa import question_first
from backend.v10 import engine
from backend.challenge10 import ChallengeInput

class Reviewer:
    def __init__(self, label='CONTRADICTED', bad='2015', replacement='2010'):
        self.label=label;self.bad=bad;self.replacement=replacement;self.calls=[]
    def ask(self,model,system,user,**kw):
        obj=json.loads(user);self.calls.append((system,obj))
        if 'EXTRACTIVE QA' in system:
            assert 'claim' not in obj
            assert len(obj['passages'])<=4
            direct=next((p for p in obj['passages'] if 'founded in 2010' in p['text']),None)
            if not direct:return {}
            return {'document_id':direct['document_id'],'quote':direct['text'],'answer':'2010'}
        if 'QUOTE-ONLY QA' in system:
            assert 'claim' not in obj
            return {'direct':True,'answer':'2010'}
        if 'CORRECTION CHECK' in system:return {'supported':True}
        if 'COMPARE ANSWERS' in system:
            return {'label':self.label,'error_span':self.bad,'replacement':self.replacement,'reason':'Date mismatch'}
        raise AssertionError(system)

def test_bounded_batches_find_later_source():
    sources=[{'document_id':str(i),'text':'Unrelated text'} for i in range(8)]+[{'document_id':'correct','text':'The library was founded in 2010.'}]
    r=Reviewer();votes=question_first('The library was founded in 2015.','When was the library founded?',sources,(r,'fixture'))
    assert votes[-1]['label']=='CONTRADICTED' and votes[-1]['document_id']=='correct'
    assert votes[-1]['relation_audit']['span']['text']=='2015'
    assert len([c for c in r.calls if 'EXTRACTIVE QA' in c[0]])==3

def test_fake_replacement_not_accepted():
    src=[{'document_id':'D','text':'The library was founded in 2010.'}]
    votes=question_first('The library was founded in 2015.','When was the library founded?',src,(Reviewer(replacement='2000'),'fixture'))
    assert all(v['label']=='INSUFFICIENT_EVIDENCE' for v in votes)

def test_unchanged_reference_cannot_be_struck():
    src=[{'document_id':'D','text':'The library was founded in 2010.'}]
    votes=question_first('The library was founded in 2010.','When was the library founded?',src,(Reviewer(bad='2010'),'fixture'))
    assert all(v['label']=='INSUFFICIENT_EVIDENCE' for v in votes)

def test_grounded_example_no_strike():
    src=[{'document_id':'D','text':'The library was founded in 2010.'}]
    votes=question_first('The library was founded in 2010.','When was the library founded?',src,(Reviewer(label='SUPPORTED'),'fixture'))
    assert votes[-1]['label']=='SUPPORTED' and votes[-1]['relation_audit']['span'] is None

def test_model_percentages_are_actual_outputs(monkeypatch):
    req=ChallengeInput(question='When was the library founded?',ai_answer='The library was founded in 2015.',retrieved_documents=['The library was founded in 2010.'],language='en')
    monkeypatch.setattr(engine,'get_llm',lambda *a:((Reviewer(),'fixture'),'fixture'))
    monkeypatch.setattr(engine,'run_nli',lambda *a:None)
    d=engine.analyze(req)
    risk=d['hallucination_risk']['probability']
    assert d['confidence']['screening_confidence']==round(risk if d['model_prediction']=='HALLUCINATED' else 1-risk,4)
    assert d['confidence']['calibrated_confidence'] is None and d['claims'][0]['nli_selected'] is None
    assert d['claims'][0]['suspicious_span']['text']=='2015'

def test_wrong_relation_rejected_even_with_real_value():
    class BadReviewer(Reviewer):
        def ask(self,model,system,user,**kw):
            obj=json.loads(user)
            if 'EXTRACTIVE QA' in system:return {'document_id':'D','quote':obj['passages'][0]['text'],'answer':'11 metres'}
            if 'QUOTE-ONLY QA' in system:return {'direct':True,'answer':'11 metres'}
            if 'COMPARE ANSWERS' in system:return {'label':'CONTRADICTED','error_span':'New York City','replacement':'11 metres'}
            if 'CORRECTION CHECK' in system:return {'supported':False}
            raise AssertionError(system)
    src=[{'document_id':'D','text':'The Eiffel Tower is taller than the Chrysler Building by 11 metres.'}]
    out=question_first('The Eiffel Tower is located in New York City.','Where is the Eiffel Tower located?',src,(BadReviewer(),'fixture'))
    assert all(x['label']=='INSUFFICIENT_EVIDENCE' for x in out)

def test_probe_count_not_fabricated():
    from backend.v10.independent_qa import probing_questions
    class Probe:
        def ask(self,*a,**k):return {'questions':['Where is it?','Where is it?','What city contains the tower?']}
    assert probing_questions('The tower is in X.','Where is it?',(Probe(),'fixture'),5)==['Where is it?','What city contains the tower?']
