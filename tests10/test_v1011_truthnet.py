import json
from pathlib import Path
import numpy as np
import pytest
from backend.v10 import engine,truthnet,neural_ranker,semantic_fusion
from backend.challenge10 import ChallengeInput
ROOT=Path(__file__).resolve().parents[1]

def sample():return ChallengeInput(question='Where is Canada located?',ai_answer='Canada is located in Africa.',retrieved_documents=['Canada is a country in North America.'],language='en')

def test_saved_neural_network_shapes_and_real_outputs():
    m=truthnet.load();assert m is not None
    assert m['fc1.weight'].shape==(192,1308) and m['fc2.weight'].shape==(96,192) and m['fc3.weight'].shape==(48,96)
    assert m['token_embed.weight'].shape==(4096,24)
    r=truthnet.response('What gas?','Nitrogen.','Photosynthesis releases oxygen.','en');assert r['available'] and 0<=r['probability']<=1
    c=truthnet.claim('What gas?','Nitrogen.','Photosynthesis releases oxygen.','en',offset=7);assert abs(sum(c['probabilities'].values())-1)<.001
    for t in c['suspicious_tokens']:assert 'Nitrogen.'[t['start']-7:t['end']-7]==t['text']

def test_neural_aggregation_real_and_report():
    r=truthnet.aggregate('What gas?','Nitrogen.','Photosynthesis releases oxygen.','en');assert r['available'] and r['validation_selected'];assert 0<=r['probability']<=1
    j=json.loads((ROOT/'models/truthnet_aggregate_metrics.json').read_text());assert j['enabled_by_validation'] and j['test_count']==2237

def test_scope_and_mc_dropout():
    assert not truthnet.response('چه؟','تهران','سند','fa')['available'];assert not truthnet.response('q','a','','en')['available']
    u=truthnet.mc_uncertainty('What gas?','Nitrogen.','Photosynthesis releases oxygen.','en');assert u['samples']==16 and 0<=u['std_probability']<=.5

def test_integration_neural_preserves_evidence_verdict_and_offsets():
    r=engine.analyze(sample(),provider='off');assert r['grounded_or_hallucinated']=='HALLUCINATED';assert r['claims'][0]['suspicious_span']['text']=='Africa';assert r['deep_learning']['response']['available'];assert r['claims'][0]['truthnet']['available'];assert r['evidence_risk']['probability'] is None
    assert r['deep_learning']['neural_judge_disagreement']==(r['deep_learning']['response']['prediction']!='HALLUCINATED')
    assert not r['deep_learning']['semantic_fusion']['available']

def test_neural_with_actual_nli_interface_and_fact_trace(monkeypatch):
    monkeypatch.setattr(engine,'run_nli',lambda a,b:{'label':'CONTRADICTED','scores':{'SUPPORTED':.01,'CONTRADICTED':.97,'INSUFFICIENT_EVIDENCE':.02},'method':'controlled fixture'})
    r=engine.analyze(sample(),provider='off');assert r['claims'][0]['nli'];assert r['claims'][0]['judge_trace']['nli']=='CONTRADICTED';x=semantic_fusion.features(r);assert len(x)==len(semantic_fusion.FEATURE_NAMES);assert x[semantic_fusion.FEATURE_NAMES.index('nli_conflict_max')]==pytest.approx(.97);assert x[semantic_fusion.FEATURE_NAMES.index('fact_checked_fraction')]==1

def test_neural_error_does_not_break_main_pipeline(monkeypatch):
    def fail(*a,**k):raise RuntimeError('controlled failure')
    monkeypatch.setattr(truthnet,'response',fail);monkeypatch.setattr(truthnet,'claim',fail);r=engine.analyze(sample(),provider='off');assert r['grounded_or_hallucinated']=='HALLUCINATED';assert not r['deep_learning']['response']['available'];assert not r['claims'][0]['truthnet']['available']

def test_neural_rag_shadow_not_overriding_existing_rank(monkeypatch):
    monkeypatch.setenv('TG_RESEARCH_SHADOW','1')
    docs=sample().retrieved_documents;ret=engine.HybridRetriever(docs);out=ret.search('Canada is located in Africa.',question='Where is Canada located?');assert out and out[0].get('neural_rank_role')=='shadow_only'
    monkeypatch.setattr(neural_ranker,'rank',lambda *a:None);old=ret.search('Canada is located in Africa.',question='Where is Canada located?');assert [p['id'] for p in out]==[p['id'] for p in old]

def test_optional_full_fusion_not_fabricated():
    r=engine.analyze(sample(),provider='off');assert not semantic_fusion.predict(r)['available'];assert r['evidence_risk']['probability'] is None

def test_torch_numpy_parity():
    torch=pytest.importorskip('torch');from tools.train_truthnet import TruthNet
    torch.set_num_threads(1);m=truthnet.load();net=TruthNet(1308);net.load_state_dict(torch.load(ROOT/'models/truthnet_v1011.pt',map_location='cpu',weights_only=True));net.eval();x=truthnet.pair_input('What gas?','Nitrogen.','Photosynthesis releases oxygen.');scaled=x.copy();scaled[-28:]=(scaled[-28:]-m['feature_mean'])/m['feature_scale'];ids,aux,_=truthnet.token_inputs('Nitrogen.','Photosynthesis releases oxygen.');h=truthnet.trunk(x,m)
    with torch.no_grad():r,c,t=net(torch.tensor(scaled[None,:]),torch.tensor(ids[None,:]),torch.tensor(aux[None,:]));assert np.allclose(r.numpy(),truthnet.linear(h,m,'response_head'),atol=1e-4);assert np.allclose(c.numpy()[0],truthnet.linear(h,m,'claim_head'),atol=1e-4);assert np.allclose(t.numpy()[0],truthnet.token_logits(h,ids,aux,m),atol=1e-4)
