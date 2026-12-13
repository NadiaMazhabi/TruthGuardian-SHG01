"""Explicit real online smoke test. No mock results, no training, no API key in output.
Only sends these fixed public questions; run after model installation.
"""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10 import engine,model_registry
from backend.challenge10 import ChallengeInput
from backend.providers import read_env_file
read_env_file(ROOT)
print('V10.8 LIVE CHECK: this test queries the web for public examples.',flush=True)
reg=model_registry.discover();print('Local models:',[m['id'] for m in reg['local_models']],flush=True)
nli=engine.get_nli();emb=engine.get_encoder();print('NLI:',bool(nli[0]),nli[1],flush=True);print('Embedding:',bool(emb[0]),emb[1],flush=True)
# No cloud upload: explicitly local if detected, otherwise model-free source checks.
provider='ollama' if any(m['provider']=='ollama' for m in reg['local_models']) else 'builtin' if reg['builtin_installed'] else 'off'
reports=[];passed=True
cases=[('wrong_location','Where is the Eiffel Tower located?','The Eiffel Tower is located in New York City.','HALLUCINATED','New York City'),('right_location','Where is the Eiffel Tower located?','The Eiffel Tower is located in Paris, France.','GROUNDED',None)]
for name,q,a,want,span in cases:
    print('\nCASE',name,flush=True)
    try:
        r=engine.analyze(ChallengeInput(question=q,ai_answer=a,language='en'),provider=provider,web_opt_in=True,emit=lambda s,m: print(f'[{s}] {m}',flush=True))
        c=r['claims'][0];ok=r['grounded_or_hallucinated']==want and r['search_summary']['excerpts']>0 and bool(c.get('evidence')) and (not span or (c.get('suspicious_span') or {}).get('text')==span)
        reports.append({'case':name,'passed':ok,'expected':want,'report':r});print('PASS' if ok else 'FAIL',r['grounded_or_hallucinated'],flush=True)
    except Exception as exc:
        ok=False;reports.append({'case':name,'passed':False,'error':str(exc)[:500]});print('FAIL',type(exc).__name__,str(exc)[:300],flush=True)
    passed &= ok
path=ROOT/'logs'/'v108_live_check.json';path.parent.mkdir(exist_ok=True);path.write_text(json.dumps({'local_model_ids':[x['id'] for x in reg['local_models']],'nli_ready':bool(nli[0]),'embedding_ready':bool(emb[0]),'provider':provider,'passed':passed,'results':reports},ensure_ascii=False,indent=2),encoding='utf8');print('Saved:',path,flush=True);sys.exit(0 if passed else 1)
