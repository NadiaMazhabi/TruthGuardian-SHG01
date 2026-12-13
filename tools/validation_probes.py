"""Small controlled diagnostics. Each language has one example per NLI label."""
import sys,csv,time,json,resource
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from backend.v10 import engine
from backend.challenge10 import RetrievedDocument,ChallengeInput
sets={'en':['The box is blue.','The box is red.','The box is heavy.'],'fa':['جعبه آبی است.','جعبه قرمز است.','جعبه سنگین است.'],'fr':['La boîte est bleue.','La boîte est rouge.','La boîte est lourde.'],'de':['Die Kiste ist blau.','Die Kiste ist rot.','Die Kiste ist schwer.'],'es':['La caja es azul.','La caja es roja.','La caja es pesada.'],'ko':['상자는 파란색이다.','상자는 빨간색이다.','상자는 무겁다.'],'ru':['Коробка синяя.','Коробка красная.','Коробка тяжёлая.']}
out=root/'reports/validation'
rows=[];assert engine.get_nli()[0] is not None
for lang,arr in sets.items():
 for gold,h in zip(['SUPPORTED','CONTRADICTED','INSUFFICIENT_EVIDENCE'],arr):
  a=time.perf_counter();s=engine.run_nli(arr[0],h);rows.append([lang,arr[0],h,gold,s['label'],time.perf_counter()-a])
with (out/'language_probes.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['language','premise','hypothesis','expected','actual','seconds']);w.writerows(rows)
cases=json.loads((root/'data/team_scenarios.json').read_text())['cases'];docs=[];queries=[]
for c in cases:
 sample=ChallengeInput.model_validate(c['sample'])
 if len(sample.retrieved_documents)!=1:continue
 text=sample.retrieved_documents[0].text
 if any(d.text==text for d in docs):continue
 docs.append(RetrievedDocument(id=c['id'],text=text,title='',language='en'));queries.append((c['id'],sample.ai_answer))
retriever=engine.HybridRetriever(docs)
with (out/'retrieval.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['expected_id','first_id','rank_in_top5','seconds'])
 for key,q in queries:
  a=time.perf_counter();ids=[v['document_id'] for v in retriever.search(q,limit=5)];w.writerow([key,ids[0],ids.index(key)+1 if key in ids else '',time.perf_counter()-a])
(out/'probe_resources.json').write_text(json.dumps({'peak_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'scope':'Multilingual NLI and lexical retrieval probe process'},indent=2))
