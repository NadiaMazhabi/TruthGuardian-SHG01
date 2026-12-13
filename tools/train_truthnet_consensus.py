"""Train a neural meta-classifier on held-out raw TruthNet output, no gold spans at inference."""
import argparse,ast,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,brier_score_loss
from backend.v10 import truthnet as rt
from backend.v10 import neural_consensus as nc
from tools.train_v10_ragtruth import metrics

def split(g,seed,frac):return next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=seed).split(np.arange(len(g)),groups=g))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'notebook_training_outputs'/'consensus');args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);torch.manual_seed(19);torch.set_num_threads(2);rng=np.random.default_rng(19);m=rt.load();assert m is not None;refined=nc.load_refined();oldmodel=rt.load_aggregate();assert refined is not None and oldmodel is not None
    rows=[]
    with (ROOT/'data/RAGTruth.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            if r['quality']!='good' or not r['context'].strip() or not r['output'].strip():continue
            try:l=ast.literal_eval(r['hallucination_labels_processed'])
            except (ValueError,SyntaxError):continue
            rows.append((r['query'],r['output'],r['context'],int(bool(l.get('evident_conflict') or l.get('baseless_info'))),hashlib.sha256(' '.join(r['context'].lower().split()).encode()).hexdigest()))
    g=np.array([r[4] for r in rows]);y=np.array([r[3] for r in rows]);dev,test=split(g,42,.15);a,b=split(g[dev],13,.17647);train_base=dev[a];val=dev[b];a,b=split(g[val],79,.5);early=val[a];cal=val[b];a,b=split(g[cal],91,.4);train=cal[a];remaining=cal[b];a,b=split(g[remaining],92,.5);valid=remaining[a];calibrate=remaining[b];parts=[train_base,early,train,valid,calibrate,test];assert all(not(set(g[x])&set(g[z])) for i,x in enumerate(parts) for z in parts[:i]);
    # Only groups never used for base weight fitting. Calibration/selection remain separate.
    idx=np.concatenate([train,valid,calibrate,test]);X={};
    for j,k in enumerate(idx):
        q,a,c,*_=rows[k];X[k]=nc.raw_pair(q,a,c,m,refined)
        if j%500==0:print('Aggregating actual neural predictions',j,'/',len(idx),flush=True)
    get=lambda i:np.stack([X[k] for k in i]);mean=get(train).mean(0);scale=get(train).std(0).clip(1e-4);T=torch.from_numpy((get(train)-mean)/scale);Y=torch.tensor(y[train],dtype=torch.float32);net=nn.Sequential(nn.Linear(T.shape[1],32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,16),nn.ReLU(),nn.Dropout(.15),nn.Linear(16,1));opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01);lossfn=nn.BCEWithLogitsLoss();best=float('inf');history=[];state=None
    for ep in range(25):
        net.train();ls=[];perm=rng.permutation(len(train))
        for j in range(0,len(perm),64):
            i=perm[j:j+64];loss=lossfn(net(T[i]).ravel(),Y[i]);opt.zero_grad();loss.backward();opt.step();ls.append(float(loss.detach()))
        net.eval();p={k:v.detach().numpy().copy() for k,v in net.state_dict().items()};p.update(mean=mean,scale=scale);z=rt.aggregate_logits(get(valid),p);vl=float(lossfn(torch.tensor(z),torch.tensor(y[valid],dtype=torch.float32)));history.append({'epoch':ep+1,'train_loss':float(np.mean(ls)),'validation_loss':vl})
        if vl<best:best=vl;state=p;epoch=ep+1
    z=rt.aggregate_logits(get(calibrate),state);calibrator=LogisticRegression(max_iter=300).fit(z.reshape(-1,1),y[calibrate]);c=float(calibrator.coef_[0,0]);b=float(calibrator.intercept_[0]);pr=lambda i:rt.sigmoid(rt.aggregate_logits(get(i),state)*c+b);base=lambda i:rt.sigmoid(get(i)[:,0]*m['response_cal_coef'][0]+m['response_cal_bias'][0]);threshold=float(max(np.linspace(.1,.9,81),key=lambda t:f1_score(y[calibrate],pr(calibrate)>=t,zero_division=0)));base_t=float(m['response_threshold'][0]);va=metrics(y[valid],pr(valid),threshold);vb=metrics(y[valid],base(valid),base_t);oldpr=lambda i:rt.sigmoid(rt.aggregate_logits(get(i)[:,:14],oldmodel)*oldmodel['cal_coef'][0]+oldmodel['cal_bias'][0]);oldthreshold=float(oldmodel['threshold'][0]);oldval=metrics(y[valid],oldpr(valid),oldthreshold);enabled=va['f1']>oldval['f1'] and va['brier']<=oldval['brier'];state.update(cal_coef=[c],cal_bias=[b],threshold=[threshold],enabled=[enabled]);np.savez_compressed(args.out/'truthnet_consensus.npz',**state);rep={'architecture':'28 actual neural response/claim/token features from two independently trained seeds -> Dense32 -> Dense16 -> sigmoid','train':len(train),'validation':len(valid),'calibration':len(calibrate),'test_count':len(test),'best_epoch':epoch,'history':history,'validation':{'aggregate':va,'response':vb,'previous_aggregate_same_runtime':oldval},'test':{'aggregate':metrics(y[test],pr(test),threshold),'response':metrics(y[test],base(test),base_t),'previous_aggregate_same_runtime':metrics(y[test],oldpr(test),oldthreshold)},'enabled_by_validation':bool(enabled),'limits':'Meta-training on base-held-out context groups; raw features use all runtime sentences, no annotation-informed selection. Historical test; no NLI/LLM/FactScore verification features because no real semantic runtime available. Validation reused for early stop; small folds, calibration-domain only. Current sentence splitter used for both candidates; historical test is not a new independent test.'};(args.out/'truthnet_consensus_metrics.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2),flush=True)
if __name__=='__main__':main()
