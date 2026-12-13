"""Measure label-conditional evidence verdict reliability in short English RAGTruth QA."""
import ast,csv,hashlib,json,random,sys
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from backend.v10 import engine
from backend.challenge10 import ChallengeInput,RetrievedDocument
out=root/'reports/V11'
def main():
    assert engine.get_nli()[0] and not engine.get_encoder()[0]
    rows=list(csv.DictReader((root/'data/RAGTruth.csv').open()))
    random.Random(4411).shuffle(rows);seen=set();counts=Counter()
    with (out/'verdict_calibration.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['row','group','split','gold','verdict'])
        for r in rows:
            a,c=r['output'],r['context']
            if r['quality']!='good' or r['task_type']!='QA' or not 4<=len(a.split())<=65 or not 1<=len(c.split())<=400:continue
            g=hashlib.sha256(' '.join(c.casefold().split()).encode()).hexdigest()
            split='calibration' if int(g[:8],16)%3 else 'audit'
            if g in seen or counts[split]>=(180 if split=='calibration' else 90):continue
            seen.add(g);counts[split]+=1
            r0=engine.analyze(ChallengeInput(language='en',question=r['query'],ai_answer=a,retrieved_documents=[RetrievedDocument(id='D1',text=c)]),provider='off',web_opt_in=False)
            labs=ast.literal_eval(r['hallucination_labels_processed'])
            gold='HALLUCINATED' if labs['evident_conflict'] or labs['baseless_info'] else 'GROUNDED'
            w.writerow([r['id'],g,split,gold,r0['grounded_or_hallucinated']]);f.flush()
            if sum(counts.values())==270:break
    raw=list(csv.DictReader((out/'verdict_calibration.csv').open()));results={}
    for verdict in ['GROUNDED','HALLUCINATED']:
        by={}
        for split in ['calibration','audit']:
            subset=[r for r in raw if r['split']==split and r['verdict']==verdict]
            by[split]={'correct':sum(r['gold']==verdict for r in subset),'n':len(subset)}
        results[verdict]=by
    (out/'verdict_stats.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
