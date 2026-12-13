"""Compare V10.13 refit-per-query and V10.14 reusable character index.
Fixed local sample, no LLM, dense retrieval or network. Not an end-to-end benchmark.
"""
import csv, json, time, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.v10.text_robustness import CharacterIndex,character_rank
rows=[];seen=set()
with (ROOT/'data/RAGTruth.csv').open(encoding='utf8') as f:
    for r in csv.DictReader(f):
        c=r['context'].strip()
        if c and c not in seen:
            seen.add(c);rows.append(c[:2200])
        if len(rows)==60:break
queries=[' '.join(r.split()[:14]) for r in rows]
a=time.perf_counter();old=[character_rank(q,rows,10) for q in queries];old_s=time.perf_counter()-a
a=time.perf_counter();index=CharacterIndex(rows);new=[index.rank(q,10) for q in queries];new_s=time.perf_counter()-a
assert old==new
result={'passages':len(rows),'queries':len(queries),'old_refit_seconds':round(old_s,4),'new_reuse_seconds':round(new_s,4),'speedup':round(old_s/new_s,2),'identical_ranking':old==new,'scope':'character TF-IDF only; not full analysis or live search. Old refit pattern reproduced using same vectorizer parameters.'}
print(json.dumps(result,indent=2));(ROOT/'reports/v1014_char_benchmark.json').write_text(json.dumps(result,indent=2))
