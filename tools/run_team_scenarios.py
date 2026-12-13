"""Offline team scenario smoke/evaluation report; does not masquerade as a benchmark.
Sample scenarios have human-provided labels and may be ambiguous. No network/model download.
"""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.challenge10 import ChallengeInput
from backend.v10.engine import analyze
ROOT=Path(__file__).resolve().parents[1]
source=json.loads((ROOT/'data'/'team_scenarios.json').read_text(encoding='utf8'))
results=[]
for case in source['cases']:
    sample=ChallengeInput.model_validate(case['sample']);pred=analyze(sample,provider='off')
    results.append({'case_id':case['id'],'expected':case['expected_response_label'],
                    'v10_evidence_verdict':pred['grounded_or_hallucinated'],
                    'trained_response_flag':pred['hallucination_risk'].get('trained_prediction','UNAVAILABLE'),
                    'trained_ragtruth_risk':pred['hallucination_risk'].get('probability'),
                    'reason':pred['decision_basis']})
report=ROOT/'reports'/'v10_team_scenarios_audit.csv';report.parent.mkdir(exist_ok=True)
with report.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
print('Scenarios:',len(results),'actual evidence-level verdicts:',{v:sum(x['v10_evidence_verdict']==v for x in results) for v in set(x['v10_evidence_verdict'] for x in results)})
print('Saved:',report)
print('Note: zero claim-level verification without optional NLI or quote-verifying LLM is expected; review before competition.')
