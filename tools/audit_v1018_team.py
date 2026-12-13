import json,csv,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.challenge10 import ChallengeInput
from backend.v10.engine import analyze
cases=json.loads((ROOT/'data/team_scenarios.json').read_text(encoding='utf8'))['cases'];rows=[]
for c in cases:
    r=analyze(ChallengeInput.model_validate(c['sample']),provider='off',web_opt_in=False)
    s=r['screening_summary'];rows.append({'id':c['id'],'gold':c['expected_response_label'],'evidence_verdict':r['grounded_or_hallucinated'],'screening_prediction':s.get('prediction'),'screening_risk':s.get('probability'),'checked':r['factual_support']['assessed_count'],'total':r['factual_support']['total_count']})
with (ROOT/'reports/v1018_team_audit.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('evidence',dict(Counter(x['evidence_verdict'] for x in rows)));print('screening',dict(Counter(x['screening_prediction'] for x in rows)));print('contradicted team cases predicted grounded',sum(x['gold']=='CONTRADICTED' and x['screening_prediction']=='GROUNDED' for x in rows))
