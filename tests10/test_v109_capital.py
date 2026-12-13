"""Reproduce user report with verbatim search excerpts; not a live search test."""
import pytest
from backend.v10.capital_relation import assess_capital,parse_capital_claim
from backend.challenge10 import ChallengeInput
from backend.v10 import engine,search
Q='the capital of iran?'
FALSE='the capital of iran is new york.'
TRUE='The capital of Iran is Tehran.'
ROWS=[('Tehran - Wikipedia','https://en.wikipedia.org/wiki/Tehran','Tehran[a] is the capital and largest city of Iran. [7] It is also the capital of Tehran province and the administrative center for Tehran County and its Central District. [8]'),('Iran - Wikipedia','https://en.wikipedia.org/wiki/Iran',"It is divided into five regions with 31 provinces. Tehran is the nation's capital and largest city and serves as its primary economic center."),('What Is The Capital City Of Iran?','https://www.worldatlas.com/articles/what-is-the-capital-city-of-iran.html',"Sep 25, 2018 · Tehran is Iran's capital city. It is also the capital of the Iranian province with which it shares its name.")]
def src(t):return [{'id':str(i),'document_id':str(i),'text':x} for i,x in enumerate(t)]
def provider_rows():return [{'title':a,'url':b,'excerpt':c,'origin':'search_excerpt'} for a,b,c in ROWS]
@pytest.mark.parametrize('claim,verdict',[(FALSE,'CONTRADICTED'),(TRUE,'SUPPORTED'),('New York is the capital of Iran.','CONTRADICTED'),("Iran's capital is Tehran.",'SUPPORTED')])
def test_capital_verbatim(claim,verdict):
 r=assess_capital(claim,src([x[2] for x in ROWS]));assert r['verdict']==verdict
 if verdict=='CONTRADICTED':assert claim[r['span']['start']:r['span']['end']]==r['span']['text'] and r['span']['replacement']=='Tehran'
 assert any(r['evidence']['quote'] in row[2] for row in ROWS)
@pytest.mark.parametrize('claim,source,replacement',[('The capital of Japan is Kyoto.','Tokyo is the capital of Japan.','Tokyo'),('The capital of Canada is Toronto.',"Canada's capital is Ottawa.",'Ottawa'),('The capital of Exampleland is Elm.','The capital of Exampleland is Oak.','Oak')])
def test_generalization(claim,source,replacement):
 r=assess_capital(claim,src([source]));assert r['verdict']=='CONTRADICTED' and r['span']['replacement']==replacement
@pytest.mark.parametrize('source',['Tehran was the capital of Iran.','Tehran is not the capital of Iran.','Tehran is the proposed capital of Iran.','Tehran is the capital of Iran Province.','Paris is the capital of France.','New York is the capital of Iran and Toronto is the capital of Canada.'])
def test_not_current_matching_capital(source):assert assess_capital(FALSE,src([source])) is None

def test_conflicting_sources():assert assess_capital(FALSE,src(['Tehran is the capital of Iran.','New York is the capital of Iran.']))['verdict']=='INSUFFICIENT_EVIDENCE'
def test_compound_claim_abstains():assert parse_capital_claim('The capital of Iran is Tehran and it has 100 people.') is None
@pytest.mark.parametrize('answer,verdict',[(FALSE,'HALLUCINATED'),(TRUE,'GROUNDED')])
def test_real_engine_search_replay(monkeypatch,answer,verdict):
 queries=[]
 def web(q,lang):queries.append(q);return provider_rows()
 def wiki(q,lang):raise ConnectionError('controlled Wikipedia failure')
 monkeypatch.setattr(search,'ddg',web);monkeypatch.setattr(search,'wiki',wiki)
 r=engine.analyze(ChallengeInput(question=Q,ai_answer=answer,language='en'),provider='off',web_opt_in=True)
 assert r['grounded_or_hallucinated']==verdict and r['search_summary']['excerpts']>0
 assert any('capital of iran' in q.lower() for q in queries) and not any('new york' in q.lower() for q in queries)
 assert r['evidence_risk']['probability'] is None
 assert 0<=r['hallucination_risk']['probability']<=1
 if verdict=='HALLUCINATED':assert r['claims'][0]['suspicious_span']['text']=='new york'
 print(verdict,r['hallucination_risk']['probability'],r['confidence']['screening_confidence'])
