"""Measure repeated identical NLI pair calls inside and outside one analysis cache."""
import json,sys,time,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from backend.v10 import engine
a,b='The archive opens on Saturday.','The archive closes on Saturday.'
assert engine.run_nli(a,b)
def block():
    return [engine.run_nli(a,b) for _ in range(3)]
times={'without_cache':[],'per_request_cache':[]}
for _ in range(3):
    for k,fn in [('without_cache',block),('per_request_cache',engine._per_analysis(block))]:
        t=time.perf_counter();scores=fn();times[k].append(time.perf_counter()-t)
        assert scores[0]==scores[1]==scores[2]
(root/'reports/V11/repeated_pair_seconds.json').write_text(json.dumps(times,indent=2))
