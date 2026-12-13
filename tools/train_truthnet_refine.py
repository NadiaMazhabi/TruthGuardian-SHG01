"""Multi-task PyTorch training, grouped split, separate calibration and test."""
import argparse,ast,csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,log_loss,classification_report,confusion_matrix
from scipy.optimize import minimize_scalar
from backend.v10 import truthnet as rt
from tools.train_v10_span import tokenize_sentence
from tools.train_v10_ragtruth import metrics

def split(groups,seed=42,frac=.15):return next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=seed).split(np.arange(len(groups)),groups=groups))
class TruthNet(nn.Module):
    def __init__(self,width):
        super().__init__();self.fc1=nn.Linear(width,192);self.fc2=nn.Linear(192,96);self.fc3=nn.Linear(96,48);self.drop=nn.Dropout(.18);self.response_head=nn.Linear(48,1);self.claim_head=nn.Linear(48,3);self.token_embed=nn.Embedding(rt.VOCAB,24,padding_idx=0);self.token_fc=nn.Linear(24*3+6+48,48);self.token_head=nn.Linear(48,1)
    def forward(self,x,ids,aux):
        h=self.drop(F.relu(self.fc1(x)));h=self.drop(F.relu(self.fc2(h)));h=self.drop(F.relu(self.fc3(h)));r=self.response_head(h).squeeze(-1);c=self.claim_head(h);e=self.token_embed(ids);z=torch.zeros_like(e[:,:1]);left=torch.cat([z,e[:,:-1]],1);right=torch.cat([e[:,1:],z],1);a=torch.cat([e,left,right,aux,h[:,None,:].expand(-1,ids.shape[1],-1)],dim=-1);return r,c,self.token_head(self.drop(F.relu(self.token_fc(a)))).squeeze(-1)
def build_data():
    X=[]; y=[]; cls=[]; group=[]; tasks=[]; tok=[]; aux=[]; targets=[]; mask=[]
    with (ROOT/'data/RAGTruth.csv').open(encoding='utf8',newline='') as f:
        for i,r in enumerate(csv.DictReader(f)):
            if r['quality']!='good' or not r['context'].strip() or not r['output'].strip():continue
            try: labels=ast.literal_eval(r['hallucination_labels_processed']);sp=json.loads(r['hallucination_labels'])
            except (ValueError,SyntaxError):continue
            sp=[a for a in sp if isinstance(a.get('start'),int) and isinstance(a.get('end'),int) and 0<=a['start']<a['end']<=len(r['output'])];c=r['context'];q=r['query'];a=r['output'];g=hashlib.sha256(' '.join(c.lower().split()).encode()).hexdigest()
            X.append(rt.pair_input(q,a,c));y.append(int(bool(labels.get('evident_conflict') or labels.get('baseless_info'))));cls.append(-1);group.append(g);tasks.append(r['task_type']);tok.append(np.zeros(rt.TOKENS,np.int64));aux.append(np.zeros((rt.TOKENS,6),np.float32));targets.append(np.zeros(rt.TOKENS,np.float32));mask.append(np.zeros(rt.TOKENS,bool));seen=set()
            for s,start,end in tokenize_sentence(a):
                overlap=[v for v in sp if max(start,v['start'])<min(end,v['end'])]; label=1 if any('conflict' in str(v.get('label_type','')).lower() for v in overlap) else 2 if overlap else 0
                if label in seen:continue
                seen.add(label);X.append(rt.pair_input(q,s,c));y.append(-1);cls.append(label);group.append(g);tasks.append(r['task_type']);ids,features,offsets=rt.token_inputs(s,c);t=np.zeros(rt.TOKENS,np.float32);valid=np.zeros(rt.TOKENS,bool)
                for j,(b,e,_) in enumerate(offsets):valid[j]=True;t[j]=int(any(max(start+b,v['start'])<min(start+e,v['end']) for v in overlap))
                tok.append(ids);aux.append(features);targets.append(t);mask.append(valid)
            if i and i%2000==0:print('Feature extraction',i,flush=True)
    return tuple(map(np.asarray,(X,y,cls,group,tasks,tok,aux,targets,mask)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'notebook_training_outputs'/'refine_candidate');p.add_argument('--epochs',type=int,default=16);args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);torch.manual_seed(151);np.random.seed(151);torch.set_num_threads(3);begin=time.monotonic()
    X,y,cls,g,tasks,ids,aux,targ,mask=build_data();print('Rows',len(y),'shape',X.shape,flush=True)
    dev,test=split(g);a,b=split(g[dev],13,.17647);train=dev[a];validation=dev[b];a,b=split(g[validation],79,.5);early=validation[a];cal=validation[b];groups=[set(g[i]) for i in [train,early,cal,test]];assert all(not groups[i]&groups[j] for i in range(4) for j in range(i))
    mean=X[train,-28:].mean(0);scale=X[train,-28:].std(0).clip(1e-4);X[:,-28:]=(X[:,-28:]-mean)/scale;xt=torch.from_numpy(X);yt=torch.from_numpy(y);ct=torch.from_numpy(cls);it=torch.from_numpy(ids);at=torch.from_numpy(aux);tt=torch.from_numpy(targ);mt=torch.from_numpy(mask);model=TruthNet(X.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.008)
    rweight=torch.tensor(float((y[train]==0).sum()/max(1,(y[train]==1).sum())),dtype=torch.float32);counts=np.bincount(cls[train][cls[train]>=0],minlength=3);cw=torch.tensor((counts.sum()/np.maximum(counts,1)/3)**.5,dtype=torch.float32);pos=float(targ[train][mask[train]].sum());tw=torch.tensor(min(8.,float(mask[train].sum()-pos)/max(1,pos)),dtype=torch.float32)
    def predict(indices):
        model.eval();rs=[];cs=[];ts=[]
        with torch.no_grad():
            for j in range(0,len(indices),256):
                ix=indices[j:j+256];r,c,t=model(xt[ix],it[ix],at[ix]);rs.append(r.numpy());cs.append(c.numpy());ts.append(t.numpy())
        return np.concatenate(rs),np.concatenate(cs),np.concatenate(ts)
    def early_loss(i,pred):
        r,c,t=pred;rr=y[i]>=0;cc=cls[i]>=0;mm=mask[i];return float(log_loss(y[i][rr],rt.sigmoid(r[rr]),labels=[0,1])+log_loss(cls[i][cc],rt.softmax(c[cc]),labels=[0,1,2])+log_loss(targ[i][mm],rt.sigmoid(t[mm]),labels=[0,1]))
    best=float('inf');history=[];best_state=None
    for ep in range(args.epochs):
        model.train();perm=np.random.permutation(train);losses=[]
        for j in range(0,len(perm),192):
            ix=perm[j:j+192];r,c,t=model(xt[ix],it[ix],at[ix]);rr=yt[ix]>=0;cc=ct[ix]>=0;mm=mt[ix];loss=r.sum()*0
            if rr.any():loss=loss+F.binary_cross_entropy_with_logits(r[rr],yt[ix][rr].float(),pos_weight=rweight)
            if cc.any():loss=loss+F.cross_entropy(c[cc],ct[ix][cc],weight=cw)
            if mm.any():loss=loss+.6*F.binary_cross_entropy_with_logits(t[mm],tt[ix][mm],pos_weight=tw)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();losses.append(float(loss.detach()))
        ev=early_loss(early,predict(early));history.append({'epoch':ep+1,'train_weighted_loss':float(np.mean(losses)),'early_stop_log_loss_sum':ev});print(history[-1],flush=True)
        if ev<best:best=ev;best_state={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=ep+1
        if ep+1-best_epoch>=4:break
    model.load_state_dict(best_state);cp=predict(cal);tp=predict(test)
    def binary_cal(logits,labels):
        c=LogisticRegression(max_iter=300).fit(logits.reshape(-1,1),labels);return float(c.coef_[0,0]),float(c.intercept_[0])
    rc=y[cal]>=0;cc=cls[cal]>=0;mc=mask[cal];rs,rb=binary_cal(cp[0][rc],y[cal][rc]);ts,tb=binary_cal(cp[2][mc],targ[cal][mc]);temperature=float(minimize_scalar(lambda temp:log_loss(cls[cal][cc],rt.softmax(cp[1][cc]/temp),labels=[0,1,2]),bounds=(.3,5),method='bounded').x)
    def thr(labels,p):return float(max(np.linspace(.1,.9,81),key=lambda t:f1_score(labels,p>=t,zero_division=0)))
    rthr=thr(y[cal][rc],rt.sigmoid(cp[0][rc]*rs+rb));tthr=thr(targ[cal][mc],rt.sigmoid(cp[2][mc]*ts+tb))
    def evaluate(i,p):
        r,c,t=p;rr=y[i]>=0;cc=cls[i]>=0;mm=mask[i];rp=rt.sigmoid(r[rr]*rs+rb);cl=rt.softmax(c[cc]/temperature);tokp=rt.sigmoid(t[mm]*ts+tb)
        return {'response':metrics(y[i][rr],rp,rthr),'claim':{'n':int(cc.sum()),'macro_f1':float(f1_score(cls[i][cc],cl.argmax(1),average='macro')),'log_loss':float(log_loss(cls[i][cc],cl,labels=[0,1,2])),'confusion_matrix':confusion_matrix(cls[i][cc],cl.argmax(1),labels=[0,1,2]).tolist(),'report':classification_report(cls[i][cc],cl.argmax(1),labels=[0,1,2],target_names=rt.LABELS,output_dict=True,zero_division=0)},'token':metrics(targ[i][mm].astype(int),tokp,tthr)}
    report={'architecture':'Shared 3-layer dense PyTorch encoder (192,96,48; ReLU, Dropout .18), response and 3-way claim heads, learned 4096x24 token embedding, local-neighbor token head','dataset':'RAGTruth.csv; good rows; selected one sentence per label per response; native annotation offsets','split_counts':{k:{'responses':int((y[i]>=0).sum()),'claims':int((cls[i]>=0).sum()),'tokens':int(mask[i].sum()),'groups':len(set(g[i]))} for k,i in [('train',train),('early_stop',early),('calibration',cal),('test',test)]},'best_epoch':best_epoch,'loss_history':history,'response_threshold':rthr,'token_threshold':tthr,'claim_temperature':temperature,'calibration':evaluate(cal,cp),'test':evaluate(test,tp),'scope':'English dataset screening, sampled claim distribution; token labels overlap original annotation and regex token; no external/web/LLM/NLI calibration; group hash excludes exact context overlap only. Historical dataset, not fresh independent benchmark.','activation':'Auxiliary neural judge; no replacement of evidence verdict','seconds':round(time.monotonic()-begin,2)}
    pack={k:v.cpu().numpy() for k,v in best_state.items()};pack.update(feature_mean=mean,feature_scale=scale,response_cal_coef=[rs],response_cal_bias=[rb],response_threshold=[rthr],token_cal_coef=[ts],token_cal_bias=[tb],token_threshold=[tthr],claim_temperature=[temperature]);j=int(test[0]);orig=X[j].copy();orig[-28:]=orig[-28:]*scale+mean;h=rt.trunk(orig,pack);r,c,t=model(xt[j:j+1],it[j:j+1],at[j:j+1]);assert np.max(np.abs(rt.linear(h,pack,'claim_head')-c.detach().numpy()[0]))<1e-4;assert np.max(np.abs(rt.token_logits(h,ids[j],aux[j],pack)-t.detach().numpy()[0]))<1e-4
    np.savez_compressed(out/'truthnet_v1011.npz',**pack);torch.save(best_state,out/'truthnet_v1011.pt');(out/'truthnet_v1011_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
