"""Measure public engine latency on the same short corpus for both source trees."""
import csv,os,resource,statistics,sys,time,json
from pathlib import Path
src=Path(sys.argv[1]).resolve();sys.path.insert(0,str(src))
from backend.v10.engine import analyze
from backend.challenge10 import ChallengeInput
cases=json.loads((src/'data/team_scenarios.json').read_text())['cases'][:10]
def run(case):
    a=time.perf_counter();r=analyze(ChallengeInput.model_validate(case['sample']),provider='off',web_opt_in=False)
    return (time.perf_counter()-a,r['grounded_or_hallucinated'])
cold,_=run(cases[0])
rows=[]
for case in cases:
    t,v=run(case);rows.append([case['id'],t,v])
with Path(sys.argv[2]).open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['id','warm_seconds','verdict']);w.writerows(rows)
print(json.dumps(dict(cold_seconds=cold,median_seconds=statistics.median(r[1] for r in rows),throughput=len(rows)/sum(r[1] for r in rows),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
