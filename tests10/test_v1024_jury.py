from backend.v10 import engine
from backend.challenge10 import ChallengeInput,RetrievedDocument

def test_renderer_evidence_source_must_have_been_shown():
    quote='The measured voltage was three volts.'
    class Fake:
        def ask(self,*args,**kwargs):
            return {'label':'SUPPORTED','document_id':'D1','quote':quote}
    for docs in [[{'document_id':'D1','text':'x'*1300+quote}],
                 [{'document_id':'D0','text':'irrelevant'}]*10+[{'document_id':'D1','text':quote}]]:
        result=engine.llm_verify(quote,docs,(Fake(),'fixture'))
        assert result['label']=='INSUFFICIENT_EVIDENCE' and not result['verified_quote']

def test_superseded_exact_notice_abstains_despite_high_nli(monkeypatch):
    old='The seminar is scheduled for 5 October.'
    context='Earlier notice: '+old+' Later correction: It has moved to 8 October. This correction supersedes the earlier notice.'
    monkeypatch.setattr(engine,'run_nli',lambda *_:{'label':'SUPPORTED','scores':{'SUPPORTED':.99,'CONTRADICTED':.005,'INSUFFICIENT_EVIDENCE':.005}})
    r=engine.analyze(ChallengeInput(language='en',ai_answer=old,retrieved_documents=[RetrievedDocument(id='D1',text=context)]),provider='off',web_opt_in=False)
    assert r['grounded_or_hallucinated']=='REVIEW_REQUIRED'
    assert r['claims'][0]['evidence'] is None and not r['claims'][0]['nli_selected']
