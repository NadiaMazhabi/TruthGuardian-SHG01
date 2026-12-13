from backend.v10 import engine,search
from backend.v10.direct_evidence import assess_location
from backend.challenge10 import ChallengeInput,RetrievedDocument
from backend.v10.spans import sentence_spans
CLAIM='The Eiffel Tower is located in New York City.'
TRUE='The Eiffel Tower is located in Paris, France.'
Q='Where is the Eiffel Tower located?'
# Verbatim excerpts from the user's previous report, not a live web request.
ROWS=[
('Eiffel Tower - Wikipedia','https://en.wikipedia.org/wiki/Eiffel_Tower','During its construction, the Eiffel Tower surpassed the Washington Monument to become by far the tallest human-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930.'),
('List of tallest buildings in New York City','https://en.wikipedia.org/wiki/List_of_tallest_buildings_in_New_York_City','The map below shows the location of every building taller than 650 ft (198 m) in New York City. Each marker is numbered by the building\'s height rank and colored by the decade of its completion.'),
('Eiffel Tower In New York','https://travelpander.com/eiffel-tower-in-new-york/','Apr 20, 2025 · New York City has a small replica of the Eiffel Tower in Queens, near the Long Island Expressway. This replica, shorter than the original, showcases its famous design.'),
('Where is Eiffel Tower Located?','https://www.whereig.com/wonders-of-the-world/where-is-eiffel-tower.html','It held the title of the tallest man-made structure in the world until the completion of the Chrysler Building in New York City in 1930. The tower is made of iron and consists of four main legs that converge at the top to form an open lattice structure.'),
('Eiffel Tower - Wikipedia','https://en.wikipedia.org/wiki/Eiffel_Tower','The Eiffel Tower (/ ˈaɪfəl / ⓘ EYE-fəl; French: Tour Eiffel [tuʁ ɛfɛl] ⓘ) is a lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.'),
('Where is the Eiffel Tower located in Paris?','https://www.britannica.com/question/Where-is-the-Eiffel-Tower-located-in-Paris','The Eiffel Tower can be found on the Champs de Mars at 5 Avenue Anatole France within the 7th arrondissement of Paris.'),
('Where is Eiffel Tower Located?','https://www.whereig.com/wonders-of-the-world/where-is-eiffel-tower.html','Oct 22, 2025 · The Eiffel Tower is in Paris, France, on the Champ de Mars near the Seine River. Learn about its history, height, structure, observation decks, lighting, and cultural significance.'),
('Where is the Eiffel Tower?','https://worldinparis.com/where-is-the-eiffel-tower','The Eiffel Tower is in Paris, on the Left Bank and in the 7th Arrondissement, near Champ de Mars.'),
('Eiffel Tower | History, Height, & Facts','https://www.britannica.com/topic/Eiffel-Tower-Paris-France','The Eiffel Tower stands beside the Seine on the Champ de Mars in western central Paris. Finding the landmark is straightforward; choosing a station and reaching the correct security entrance takes a little more planning. The Eiffel Tower is located on the Champs de Mars at 5 Avenue Anatole France in the 7th arrondissement of Paris.')]

def provider_rows():return [{'title':title,'url':url,'excerpt':text,'origin':'search_excerpt'} for title,url,text in ROWS]
def source_rows():return [{'id':f'D{i+1}','document_id':f'D{i+1}','text':text,'url':url,'title':title} for i,(title,url,text) in enumerate(ROWS)]

def test_original_noisy_sources_are_not_in_conflict():
    out=assess_location(CLAIM,source_rows());assert out['verdict']=='CONTRADICTED';assert out['span']['text']=='New York City';assert out['span']['replacement']=='Paris, France'
    assert assess_location(TRUE,source_rows())['verdict']=='SUPPORTED'

def test_real_search_orchestration_replayed_from_provider_boundary(monkeypatch):
    queries=[]
    def web(q,lang):queries.append(q);return provider_rows()
    def wiki(q,lang):raise ConnectionError('controlled failure of Wikipedia API')
    monkeypatch.setattr(search,'ddg',web);monkeypatch.setattr(search,'wiki',wiki)
    for answer,expected in [(CLAIM,'HALLUCINATED'),(TRUE,'GROUNDED')]:
        r=engine.analyze(ChallengeInput(question=Q,ai_answer=answer,language='en'),provider='off',web_opt_in=True)
        assert r['grounded_or_hallucinated']==expected
        assert r['search_summary']['provider_errors']>0 and r['search_summary']['excerpts']>=8
        assert r['claims'][0]['evidence']['quote'] in next(d['text'] for d in r['documents'] if d['id']==r['claims'][0]['evidence']['document_id'])
        if expected=='HALLUCINATED':assert r['claims'][0]['suspicious_span']['text']=='New York City'
        assert r['evidence_risk']['probability'] is None
    assert Q in queries and 'The Eiffel Tower' in queries and not any('New York City' in q for q in queries)

def test_generalized_geography_not_memorized():
    rows=[{'id':'A','text':'The Aurora Observatory stands in western central Tromso.'},{'id':'B','text':'The Aurora Observatory is located in Tromso, Norway.'},{'id':'C','text':'The Aurora Observatory is in the district of Tromso.'}]
    result=assess_location('The Aurora Observatory is located in Oslo.',rows)
    assert result['verdict']=='CONTRADICTED' and result['span']['replacement']=='Tromso, Norway'
    assert assess_location('The Aurora Observatory is located in Norway.',rows)['verdict']=='SUPPORTED'

def test_real_disagreement_stays_unresolved():
    x=assess_location(CLAIM,[{'id':'A','text':'The Eiffel Tower is located in Paris, France.'},{'id':'B','text':'The Eiffel Tower is located in London, England.'}]);assert x['verdict']=='INSUFFICIENT_EVIDENCE'

def test_nested_relative_clause_does_not_create_new_location():
    assert assess_location(CLAIM,[{'id':'A','text':'The Eiffel Tower is a tower that was designed in New York City.'}]) is None

def test_decimal_offsets_preserved():
    s='The measurement is 3.14 cm. Dr. Smith recorded it.';spans=sentence_spans(s);assert len(spans)==2 and spans[0]['text']=='The measurement is 3.14 cm.';assert all(s[x['start']:x['end']]==x['text'] for x in spans)

def test_irrelevant_nli_vote_not_veto_direct_relation(monkeypatch):
    def nli(p,h):
        yes='Paris' in p;return {'label':'CONTRADICTED' if yes else 'SUPPORTED','scores':{'CONTRADICTED':.97 if yes else .02,'SUPPORTED':.02 if yes else .97,'INSUFFICIENT_EVIDENCE':.01},'method':'controlled NLI'}
    monkeypatch.setattr(engine,'run_nli',nli)
    docs=[RetrievedDocument(id='D1',text=ROWS[0][2]),RetrievedDocument(id='D2',text=ROWS[4][2])]
    x=engine.analyze(ChallengeInput(question=Q,ai_answer=CLAIM,retrieved_documents=docs),provider='off')
    assert x['grounded_or_hallucinated']=='HALLUCINATED' and x['claims'][0]['suspicious_span']['text']=='New York City'

def test_boosted_real_weights_are_active_and_probabilities_valid():
    from backend.v10.context_boost import load,predict
    m=load();assert m is not None and bool(m['enabled'][0])
    x=predict(CLAIM,ROWS[4][2],'en');assert x['available'];assert abs(sum(x['probabilities'].values())-1)<.001
    assert engine.learned_relation(CLAIM,ROWS[4][2],'en')['model'].startswith('V10.8')
    assert predict(CLAIM,ROWS[4][2],'fr') is None

def test_failed_ranker_not_promoted():
    from backend.v10.evidence_ranker import load,rank
    assert load() is not None and not bool(load()['enabled'][0]);assert rank(CLAIM,Q,source_rows()) is None

def test_compound_location_must_not_certify_unsupported_second_claim():
    answer='The research center is located in Qazvin and has a branch in Shiraz.'
    r=engine.analyze(ChallengeInput(ai_answer=answer,language='en',retrieved_documents=['The research center is located in Qazvin. The document does not mention any branch offices.']),provider='off')
    assert r['grounded_or_hallucinated']!='GROUNDED'

def test_wiki_legacy_two_request_fallback(monkeypatch):
    import requests
    calls=[]
    class R:
        def __init__(self,obj):self.obj=obj
        def raise_for_status(self):pass
        def json(self):return self.obj
    def get(url,params=None,**kw):
        calls.append(params)
        if params and params.get('generator'):raise requests.ConnectionError('generator blocked')
        if params and params.get('list')=='search':return R({'query':{'search':[{'pageid':7}]}})
        if params and params.get('pageids')=='7':return R({'query':{'pages':[{'title':'Eiffel Tower','fullurl':'https://en.wikipedia.org/wiki/Eiffel_Tower','extract':ROWS[4][2]}]}})
        raise requests.ConnectionError('other endpoint unavailable')
    monkeypatch.setattr(search.requests,'get',get)
    rows=search.wiki(Q,'en');assert rows[0]['excerpt']==ROWS[4][2] and len(calls)==3
