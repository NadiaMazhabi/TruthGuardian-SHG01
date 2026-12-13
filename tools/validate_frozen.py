"""Frozen V10.18 and V10.20 inference on the original context-grouped English test."""
import csv,json,sys,time,resource
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn import metrics as sk
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from tools.train_alignment_neural import collect,metrics
from backend.v10 import alignment_neural as new,window_neural as old
out=root/'reports/validation';out.mkdir(exist_ok=True)
X,y,g,tasks,parts=collect()
n=len(parts['test']);X,y,g,tasks=X[-n:],y[-n:],g[-n:],tasks[-n:]
summary={};raw=[];bins=[]
for name,rt,features in [('10.18',old,X[:,:544]),('10.20',new,X)]:
 m=rt.load();p=softmax(rt.logits(features,m)/m['temperature'].item(),axis=1);pred=p.argmax(1);score=metrics(y,p)
 for avg in ('macro','micro'):
  prec,rec,f,_=sk.precision_recall_fscore_support(y,pred,average=avg,zero_division=0)
  score.update({avg+'_precision':prec,avg+'_recall':rec,avg+'_f1':f})
 score.update(accuracy=sk.accuracy_score(y,pred),auroc_ovr_macro=sk.roc_auc_score(y,p,multi_class='ovr'),auprc_macro=sk.average_precision_score(np.eye(3)[y],p,average='macro'))
 cold=time.perf_counter();rt.logits(features,m);times=[]
 for _ in range(25):
  a=time.perf_counter();rt.logits(features,m);times.append(time.perf_counter()-a)
 score['dense_batch_median_ms']=1000*np.median(times);score['dense_samples_per_second']=n/np.median(times)
 summary[name]=score
 for i in range(n):raw.append([name,parts['test'][i],g[i],tasks[i],y[i],pred[i],*p[i]])
 idx=np.minimum((p.max(1)*10).astype(int),9)
 for j in np.unique(idx):
  v=idx==j;bins.append([name,int(j),int(v.sum()),float(p[v].max(1).mean()),float((y[v]==pred[v]).mean())])
for file,header,rows in [('predictions.csv',['model','example_index','context_sha256','task','gold','predicted','p_supported','p_conflict','p_unsupported'],raw),('reliability.csv',['model','bin','count','mean_confidence','accuracy'],bins)]:
 with (out/file).open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
summary['validation_process_peak_rss_MiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
(out/'metrics.json').write_text(json.dumps(summary,indent=2))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(6,4));ax.plot([0,1],[0,1],'--',color='gray')
for name in ['10.18','10.20']:
 b=[v for v in bins if v[0]==name];ax.plot([v[3] for v in b],[v[4] for v in b],'-o',label=name)
ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',title='English claim screening · 792 held-out examples',xlim=(0,1),ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(out/'reliability.png',dpi=160)
