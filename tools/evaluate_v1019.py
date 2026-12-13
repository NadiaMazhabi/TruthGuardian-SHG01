"""Re-run the known team set through the public analysis engine with local judges."""
import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('core','nli'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as isolated:
        if args.mode=='core':
            os.environ['TG_NLI_PATH']=str(Path(isolated)/'missing')
        os.environ['TG_EMBEDDING_PATH']=str(Path(isolated)/'missing-encoder')
        from backend.v10 import engine
        from backend.challenge10 import ChallengeInput
        nli,error=engine.get_nli()
        if (nli is not None)!=(args.mode=='nli'):
            raise RuntimeError(f'NLI configuration does not match mode {args.mode}: {error}')
        rows=[]
        for case in json.loads((ROOT/'data/team_scenarios.json').read_text(encoding='utf-8'))['cases']:
            result=engine.analyze(ChallengeInput.model_validate(case['sample']),provider='off',web_opt_in=False)
            facts=result['factual_support']
            rows.append({'id':case['id'],'gold':case['expected_response_label'],
                         'evidence_verdict':result['grounded_or_hallucinated'],
                         'screening_prediction':result['screening_summary'].get('prediction'),
                         'checked':facts['assessed_count'],'total':facts['total_count'],
                         'scored_nli_pairs':result['nli_summary']['scored_pairs'],
                         'claims':' | '.join(c['verdict'] for c in result['claims'])})
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        print(dict(Counter(r['evidence_verdict'] for r in rows)))
if __name__=='__main__':main()
