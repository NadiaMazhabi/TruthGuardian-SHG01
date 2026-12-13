"""Train a neural RAG support-sentence ranker on bundled RAGBench annotations."""
import argparse,ast,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from backend.v10.neural_ranker import features,logits

def data():
    seen=set();sets={};counts={};csv.field_size_limit(100_000_000)
    digest=lambda s:hashlib.sha256(' '.join(s.casefold().split()).encode()).hexdigest()
    for split in ('train','validation','test'):
        groups=[];new=set();skipped=0;rows=0
        for f in sorted((ROOT/'data/ragbench_samples').glob('*_'+split+'.csv')):
            with f.open(encoding='utf8') as stream:
                for r in csv.DictReader(stream):
                    try:
                        docs=ast.literal_eval(r['documents_sentences']);claims=dict(ast.literal_eval(r['response_sentences']));labels=ast.literal_eval(r['sentence_support_information']);hashes={digest(' '.join(t for _,t in doc)) for doc in docs}|{digest(r['question'])}
                        if hashes&seen:skipped+=1;continue
                        new.update(hashes);rows+=1;passages={k:t for doc in docs for k,t in doc}
                        for item in labels:
                            c=claims.get(item.get('response_sentence_key'));positive=set(item.get('supporting_sentence_keys') or [])&passages.keys()
                            if not c or not positive:continue
                            groups.append((np.stack([features(c,r['question'],v) for v in passages.values()]),np.array([k in positive for k in passages],int)))
                    except (ValueError,TypeError,SyntaxError,KeyError):continue
        seen.update(new);sets[split]=groups;counts[split]={'records':rows,'overlap_excluded':skipped,'claim_groups':len(groups),'candidate_pairs':sum(len(y) for _,y in groups)}
    assert all(sets.values()),counts
    return sets,counts
class RankNet(nn.Module):
    def __init__(self,width):
        super().__init__();self.net=nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)
def evaluate(groups,score):
    hit=[];rec=[];mrr=[]
    for x,y in groups:
        r=y[np.argsort(-score(x),kind='stable')];hit.append(bool(r[:5].sum()));rec.append(float(r[:5].sum()/max(1,y.sum())));mrr.append(1/(np.flatnonzero(r)[0]+1))
    return {'hit_at_5':float(np.mean(hit)),'recall_at_5':float(np.mean(rec)),'mrr':float(np.mean(mrr))}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'models');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True);torch.manual_seed(31);torch.set_num_threads(2);rng=np.random.default_rng(31);sets,counts=data();X=np.concatenate([x for x,y in sets['train']]).astype(np.float32);y=np.concatenate([y for x,y in sets['train']]);mean=X.mean(0);scale=X.std(0).clip(1e-4);T=torch.from_numpy((X-mean)/scale);Y=torch.tensor(y,dtype=torch.float32);net=RankNet(X.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002);lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(20.,float((y==0).sum()/max(1,y.sum())))));history=[];best=-1;state=None
    lex=lambda x:x[:,0]+x[:,1]+x[:,4]+x[:,5]
    for ep in range(10):
        net.train();losses=[];idx=rng.permutation(len(y))
        for k in range(0,len(idx),512):
            i=idx[k:k+512];loss=lossfn(net(T[i]),Y[i]);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        net.eval();pack={k:v.detach().numpy().copy() for k,v in net.state_dict().items()};pack.update(mean=mean,scale=scale);v=evaluate(sets['validation'],lambda x:logits(x,pack));history.append({'epoch':ep+1,'loss':float(np.mean(losses)),**v});print(history[-1],flush=True)
        if v['mrr']>best:best=v['mrr'];state=pack;best_epoch=ep+1
    old=evaluate(sets['validation'],lex);new=evaluate(sets['validation'],lambda x:logits(x,state));enabled=new['mrr']>old['mrr'] and new['recall_at_5']>=old['recall_at_5'];state['enabled']=[enabled];np.savez_compressed(args.out/'truthnet_reranker.npz',**state);report={'architecture':'13 features -> Dense64 -> Dense32 -> relevance logit; AdamW/ReLU/Dropout','split_counts':counts,'best_epoch':best_epoch,'validation':{'lexical':old,'neural':new},'test':{'lexical':evaluate(sets['test'],lex),'neural':evaluate(sets['test'],lambda x:logits(x,state))},'enabled_by_validation':bool(enabled),'history':history,'limits':'Small RAGBench sample, model-annotated supporting sentence keys; exact hash overlap exclusion, not general NLI or web truth. Gate compares lexical baseline, not complete hybrid RAG.'};(args.out/'truthnet_reranker_metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
