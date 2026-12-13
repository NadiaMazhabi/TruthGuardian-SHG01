"""Measure full-engine verdicts on the frozen external subset. Respect application input bounds."""
import ast,csv,sys,time
from pathlib import Path
from pydantic import ValidationError
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from backend.challenge10 import ChallengeInput
from backend.v10.engine import analyze,get_nli
assert get_nli()[0]
csv.field_size_limit(32000000)
with (root/'reports/V11/external_verdicts.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['dataset','id','expected','actual','seconds','resolved','claims'])
 for path in sorted((root/'data/ragbench_samples').glob('*_test.csv')):
  for row in csv.DictReader(path.open()):
   y=row['adherence_score'].strip().lower()
   if y not in ('true','false'):continue
   gold='GROUNDED' if y=='true' else 'HALLUCINATED'
   try:
    sample=ChallengeInput(question=row['question'],ai_answer=row['response'],retrieved_documents=ast.literal_eval(row['documents']),language='en')
   except ValidationError:
    w.writerow([path.stem,row['id'],gold,'INPUT_LIMIT','','','']);continue
   start=time.perf_counter();r=analyze(sample,provider='off');facts=r['factual_support']
   w.writerow([path.stem,row['id'],gold,r['grounded_or_hallucinated'],time.perf_counter()-start,facts['assessed_count'],facts['total_count']]);f.flush()
