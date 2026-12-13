"""Optional supervised full-judge fusion. Requires *independently labelled* cases.
JSONL rows: {"sample":{...ChallengeInput...},"label":0 or 1,"group":"external-case-group"}.
Collects real traces with supplied docs only, no web; never uses gold labels during inference.
No automatic activation if training fails. Do not use team smoke tests as training data.
"""
import argparse,hashlib,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,brier_score_loss
from backend.v10 import semantic_fusion as sf
from backend.v10 import truthnet
from tools.train_v10_ragtruth import metrics

def digest(x):return hashlib.sha256(' '.join(str(x).casefold().split()).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--out',type=Path,default=ROOT/'notebook_training_outputs'/'semantic_fusion');p.add_argument('--provider',default='off',choices=['off','ollama','builtin']);p.add_argument('--local-model',default='auto');p.add_argument('--min-cases',type=int,default=500);p.add_argument('--runtime-id',required=True,help='Record exact NLI/embedding checkpoint hashes and LLM model revision/digest; use identical TG_FUSION_RUNTIME_ID at inference');args=p.parse_args();os.environ['TG_FUSION_RUNTIME_ID']=args.runtime_id;args.out.mkdir(parents=True,exist_ok=True)
    from backend.challenge10 import ChallengeInput
    from backend.v10.engine import analyze,get_nli
    if not get_nli()[0]:raise RuntimeError('Install and verify real NLI first. No surrogate scores allowed.')
    if truthnet.load() is None:raise RuntimeError('TruthNet weights missing.')
    # Reject exact context hashes already present in the bundled base training corpus.
    import csv
    with (ROOT/'data/RAGTruth.csv').open(encoding='utf8') as f:known={digest(r['context']) for r in csv.DictReader(f)}
    rows=[json.loads(line) for line in args.input.read_text(encoding='utf8').splitlines() if line.strip()];assert len(rows)>=args.min_cases,'Need substantially more independently labeled cases.'
    data=[];seen=set();group_docs={}
    for i,r in enumerate(rows):
        if r.get('label') not in (0,1) or not r.get('group'):raise ValueError(f'Row {i}: binary gold label and group required')
        req=ChallengeInput.model_validate(r['sample']);req=req.model_copy(update={'search_mode':'supplied_only'});ctx='\n'.join(d.text for d in req.retrieved_documents);hashes={digest(ctx),*(digest(d.text) for d in req.retrieved_documents)}
        if not ctx.strip() or hashes&known:raise ValueError(f'Row {i}: missing evidence or overlaps bundled RAGTruth contexts')
        for h in hashes:
            if h in group_docs and group_docs[h]!=str(r['group']):raise ValueError('Shared document across groups; group all related cases together.')
            group_docs[h]=str(r['group'])
        key=digest(req.question+'\n'+req.ai_answer+'\n'+ctx)
        if key in seen:raise ValueError('Duplicate sample; remove duplicates')
        seen.add(key);report=analyze(req,provider=args.provider,local_model=args.local_model,web_opt_in=False)
        if not report['engines'].get('nli_pair_count'):raise RuntimeError(f'Row {i}: no real NLI inference; check installation and evidence.')
        if args.provider!='off' and not any(v.get('verified_quote') for c in report['claims'] for v in c.get('llm_votes',[])):
            # Missing LLM output is encoded with flags, but an entirely unavailable provider must not silently switch configurations.
            if report['engines'].get('llm_provider_errors'):raise RuntimeError(f'Row {i}: local LLM failed; inspect runtime.')
        data.append((sf.features(report),int(r['label']),str(r['group']),sf.signature(report)));print('Actual trace',i+1,'/',len(rows),flush=True)
    signatures={x[3] for x in data};assert len(signatures)==1,'Use one language/scope/provider/embedding configuration per model.'
    X=np.stack([x[0] for x in data]);y=np.array([x[1] for x in data]);g=np.array([x[2] for x in data]);assert len(set(g))>=40,'Need at least 40 independent groups'
    def split(idx,seed,frac):a,b=next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=seed).split(idx,groups=g[idx]));return idx[a],idx[b]
    dev,test=split(np.arange(len(y)),42,.2);train,val=split(dev,43,.4);valid,cal=split(val,44,.5);assert all(len(set(y[i]))==2 for i in [train,valid,cal,test]),'Both labels required in all splits'
    mean=X[train].mean(0);scale=X[train].std(0).clip(1e-4);T=torch.tensor((X-mean)/scale);Y=torch.tensor(y,dtype=torch.float32);torch.manual_seed(42);torch.set_num_threads(2);rng=np.random.default_rng(42);net=nn.Sequential(nn.Linear(X.shape[1],64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1));opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01);lossfn=nn.BCEWithLogitsLoss();best=float('inf');history=[];state=None
    for ep in range(35):
        net.train();ls=[];idx=rng.permutation(train)
        for j in range(0,len(idx),64):
            i=idx[j:j+64];loss=lossfn(net(T[i]).ravel(),Y[i]);opt.zero_grad();loss.backward();opt.step();ls.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():vl=float(lossfn(net(T[valid]).ravel(),Y[valid]));history.append({'epoch':ep+1,'train_loss':float(np.mean(ls)),'validation_loss':vl})
        if vl<best:best=vl;state={k:v.detach().numpy().copy() for k,v in net.state_dict().items()};state.update(mean=mean,scale=scale);best_ep=ep+1
    z=sf.logits(X[cal],state);cl=LogisticRegression().fit(z.reshape(-1,1),y[cal]);c=float(cl.coef_[0,0]);b=float(cl.intercept_[0]);pr=lambda i:1/(1+np.exp(-np.clip(sf.logits(X[i],state)*c+b,-60,60)));thr=float(max(np.linspace(.1,.9,81),key=lambda t:f1_score(y[cal],pr(cal)>=t,zero_division=0)))
    # Compare against a separately fitted prevalence baseline and real neural response prediction.
    base=np.clip(X[:,0],0,1);prior=np.full(len(y),y[train].mean());v=metrics(y[valid],pr(valid),thr);vb=metrics(y[valid],base[valid],.5);vp=metrics(y[valid],prior[valid],.5);enabled=v['f1']>vb['f1'] and v['brier']<min(vb['brier'],vp['brier']);state.update(cal_coef=[c],cal_bias=[b],threshold=[thr],enabled=[enabled],signature=[next(iter(signatures))]);np.savez_compressed(args.out/'truthnet_semantic_fusion.npz',**state);rep={'architecture':'Actual multi-judge feature vector -> Dense64 -> Dense32 -> sigmoid','signature':next(iter(signatures)),'split_counts':{'train':len(train),'validation':len(valid),'calibration':len(cal),'test':len(test)},'best_epoch':best_ep,'history':history,'feature_names':sf.FEATURE_NAMES,'validation':{'fusion':v,'neural_response':vb,'prevalence':vp},'test':{'fusion':metrics(y[test],pr(test),thr),'neural_response':metrics(y[test],base[test],.5)},'enabled_by_validation':bool(enabled),'limitations':'External dataset quality depends on independent annotation. Exact context/document duplicate checks are not a full paraphrase leakage audit. Review test and independent external benchmarks before deploying.'};(args.out/'truthnet_semantic_fusion_metrics.json').write_text(json.dumps(rep,indent=2),encoding='utf8');print(json.dumps(rep,indent=2));print('Saved research candidate only; inspect before copying to models/.')
if __name__=='__main__':main()
