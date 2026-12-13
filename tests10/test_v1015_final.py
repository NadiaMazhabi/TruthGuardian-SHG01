import json
from pathlib import Path
import numpy as np
import pytest
from backend.v10 import neural_consensus,truthnet,engine
from backend.v10.direct_evidence import assess_year,assess_count
from backend.challenge10 import ChallengeInput,RetrievedDocument
from fastapi.testclient import TestClient
from backend.api import app
ROOT=Path(__file__).resolve().parents[1]
def doc(text):return {'id':'D','text':text}
@pytest.mark.parametrize('text',['Apple was founded in 1976 or 1977.','Apple was founded in 1976–1977.','Apple was founded in 1976 BCE.'])
def test_year_alternatives_not_exact(text):assert assess_year('Apple was founded in 1976.',[doc(text)]) is None
@pytest.mark.parametrize('text',['The museum received 500 visitors in 2023, compared with 1,000 in 2024.','The museum received 500 visitors per day in 2024.','The museum received 500 visitors in 2023.'])
def test_temporal_quantity_not_attached_to_wrong_year(text):assert assess_count('The museum received 500 visitors in 2024.',[doc(text)]) is None

def test_exact_dated_count():assert assess_count('The museum received 500 visitors in 2024.',[doc('The museum received 500 visitors in 2024.')])['verdict']=='SUPPORTED'

def test_second_seed_raw_features_equal_individual_predictions():
    q='Where is the tower?';a='The tower stands in Paris.';c='The tower stands in Paris, France.';old=truthnet.load();new=neural_consensus.load_refined();assert new is not None;got=neural_consensus.raw_pair(q,a,c,old,new);assert got.shape==(28,);assert np.allclose(got[:14],truthnet.raw_aggregate(q,a,c,old),atol=1e-5);assert np.allclose(got[14:],truthnet.raw_aggregate(q,a,c,new),atol=1e-5)

def test_consensus_release_gate():
    p=ROOT/'models/truthnet_consensus_metrics.json';r=json.loads(p.read_text());m=neural_consensus.load();assert m is not None;assert bool(m['enabled'][0])==r['enabled_by_validation'];a=r['validation']['aggregate'];b=r['validation']['previous_aggregate_same_runtime'];assert bool(m['enabled'][0])==(a['f1']>b['f1'] and a['brier']<=b['brier']);assert not neural_consensus.predict('q','a','text','fa')['available']

def test_consensus_never_overrides_verdict(monkeypatch):
    monkeypatch.setenv('TG_RESEARCH_SHADOW','1')
    r=engine.analyze(ChallengeInput(ai_answer='Apple was founded in 2000.',retrieved_documents=[RetrievedDocument(id='D',text='Apple was founded in 1976.')]),provider='off');assert r['grounded_or_hallucinated']=='HALLUCINATED';assert r['deep_learning']['consensus']['available'];assert r['evidence_risk']['probability'] is None

def test_research_api_exposes_candidate_metrics():
    with TestClient(app) as c:r=c.get('/api/lab').json()['reports'];assert 'truthnet_refine' in r and 'truthnet_aggregate_refine' in r and 'truthnet_consensus' in r

def test_disabled_consensus_not_run_by_default(monkeypatch):
    monkeypatch.delenv("TG_RESEARCH_SHADOW",raising=False)
    assert not neural_consensus.load()["enabled"][0]
    monkeypatch.setattr(neural_consensus,"predict",lambda *args: pytest.fail("inactive model executed"))
    r=engine.analyze(ChallengeInput(ai_answer="Apple was founded in 1976.",retrieved_documents=[RetrievedDocument(id="D",text="Apple was founded in 1976.")]),provider="off")
    assert not r["deep_learning"]["consensus"]["available"]
