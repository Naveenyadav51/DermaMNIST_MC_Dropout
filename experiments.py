"""DermaMNIST controlled comparison. Adapted from the Week 6 teaching CNN.
Run from repository root: python experiments.py. No synthetic fallback.
"""
from pathlib import Path
import argparse, copy, hashlib, json, math, platform, random, time, urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, log_loss)
import sklearn, yaml

ROOT = Path(__file__).resolve().parent
CLASSES = ['Actinic keratoses / intraepithelial carcinoma','Basal cell carcinoma','Benign keratosis-like lesions','Dermatofibroma','Melanoma','Melanocytic nevi','Vascular lesions']
SHORT = ['akiec','bcc','bkl','df','mel','nv','vasc']
MODES = ['Baseline CNN','Dropout deterministic','MC Dropout']
COLORS = ['#64748b','#ca8a04','#087e8b']


def read_config(path=ROOT/'config.yaml'):
    with open(path) as f: cfg = yaml.safe_load(f)
    return cfg


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def device_for(cfg):
    torch.set_num_threads(cfg['training']['cpu_threads'])
    requested=cfg['training']['device']
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if requested=='auto' else requested)


def digest(path, kind='sha256'):
    h=hashlib.new(kind)
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def load_data(cfg):
    d=cfg['dataset']; variant=d['variant']; source=d['sources'][variant]
    path=ROOT/d['directory']/source['filename']; path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        tmp=path.with_suffix('.part')
        try:
            print(f'Downloading {variant}: {source["url"]}',flush=True)
            req=urllib.request.Request(source['url'],headers={'User-Agent':'DermaMNIST-academic-research/1.0'})
            with urllib.request.urlopen(req,timeout=90) as response, open(tmp,'wb') as f:
                while True:
                    chunk=response.read(1024*1024)
                    if not chunk: break
                    f.write(chunk)
            tmp.replace(path)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f'Download failed. Download {source["url"]} manually and place it at {path}. No fallback dataset is used.') from e
    if source.get('md5') and digest(path,'md5')!=source['md5']:
        raise ValueError('Archive checksum mismatch; obtain the official file again.')
    splits={}
    with np.load(path,allow_pickle=False) as data:
        for split in ['train','val','test']:
            x=np.asarray(data[f'{split}_images']); y=np.asarray(data[f'{split}_labels']).reshape(-1)
            if x.shape[1:] == (3,28,28): x=x.transpose(0,2,3,1)
            if x.shape[1:]!=(28,28,3) or x.dtype!=np.uint8 or len(x)!=len(y) or not np.array_equal(np.unique(y),np.arange(7)):
                raise ValueError(f'Unexpected image or label format in {split}: {x.shape}, {x.dtype}, {np.unique(y)}')
            splits[split]=(x,y.astype(np.int64))
    if sum(len(y) for x,y in splits.values()) != 10015: raise ValueError('Expected 10,015 DermaMNIST images.')
    if variant=='official' and [len(splits[s][1]) for s in splits]!=[7007,1003,2005]: raise ValueError('Unexpected official split sizes')
    return splits, {'variant':variant,'filename':path.name,'sha256':digest(path),'source':source['url'],'sizes':{k:len(v[1]) for k,v in splits.items()}}


def data_audit(splits, out=ROOT):
    rows=[]; hashes={}
    for split,(x,y) in splits.items():
        hashes[split]={hashlib.sha256(a.tobytes()).hexdigest() for a in x}
        for i,n in enumerate(np.bincount(y,minlength=7)):
            rows.append({'split':split,'label':i,'class':CLASSES[i],'count':int(n)})
    df=pd.DataFrame(rows); df.to_csv(out/'results/class_distribution.csv',index=False)
    overlap={f'{a}-{b}':len(hashes[a]&hashes[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
    df.pivot(index='label',columns='split',values='count')[['train','val','test']].plot.bar(figsize=(9,4),color=['#087e8b','#e0ad58','#64748b'])
    plt.xticks(range(7),SHORT,rotation=0); plt.ylabel('Images'); plt.xlabel('Class'); plt.title('Class distribution by partition'); savefig(out/'figures/class_distribution.png')
    x,y=splits['train']; fig,axs=plt.subplots(1,7,figsize=(10,2.0))
    for i,ax in enumerate(axs): ax.imshow(x[np.where(y==i)[0][0]]); ax.set_title(SHORT[i]); ax.axis('off')
    fig.suptitle('Training examples (one per class)'); savefig(out/'figures/sample_images.png')
    return overlap,df


def savefig(path):
    plt.tight_layout(); plt.savefig(path,dpi=160,bbox_inches='tight'); plt.close()


def tensor_data(splits):
    # Convert bytes to [-1,1]; no fitted preprocessing or test statistics.
    return {s:TensorDataset(torch.from_numpy(x.copy()).permute(0,3,1,2).float().div(127.5).sub(1),torch.from_numpy(y.copy()).long()) for s,(x,y) in splits.items()}


def loader(ds,cfg,seed,shuffle=False):
    return DataLoader(ds,batch_size=cfg['training']['batch_size'],shuffle=shuffle,
        num_workers=cfg['training']['num_workers'],generator=torch.Generator().manual_seed(seed))


class SimpleCNN(nn.Module):
    """Week 6 baseline: adapt channels 1 -> 3 and classes 2 -> 7.
    Only dropout changes between architectures; no batch normalisation."""
    def __init__(self,dropout=0.0):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                    nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(32*7*7,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,7))
    def forward(self,x): return self.classifier(self.features(x))


def get_loss(train, cfg, device):
    if cfg['training']['loss']=='weighted_cross_entropy':
        counts=torch.bincount(train.tensors[1],minlength=7).float()
        weights=counts.rsqrt(); weights/=weights.mean()
        return nn.CrossEntropyLoss(weight=weights.to(device))
    if cfg['training']['loss']=='cross_entropy': return nn.CrossEntropyLoss()
    raise ValueError('Unsupported loss')


def fit(data,cfg,device,seed,lr,dropout,run_id):
    seed_all(seed); model=SimpleCNN(dropout).to(device)
    criterion=get_loss(data['train'],cfg,device)
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=cfg['training']['weight_decay'])
    tr=loader(data['train'],cfg,seed,True); va=loader(data['val'],cfg,seed)
    best=-1; best_loss=float('inf'); best_epoch=0; best_state=None; stale=0; history=[]
    for epoch in range(1,cfg['training']['epochs']+1):
        model.train(); loss_sum=0; n=0; correct=0
        for x,y in tr:
            x=x.to(device); y=y.reshape(-1).to(device); opt.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,y); loss.backward(); opt.step()
            loss_sum+=loss.item()*len(y); n+=len(y); correct+=(logits.argmax(1)==y).sum().item()
        model.eval(); vp=[]; vy=[]; vloss=0; vn=0
        with torch.inference_mode():
            for x,y in va:
                x=x.to(device); y=y.reshape(-1).to(device); logits=model(x)
                vloss+=criterion(logits,y).item()*len(y); vn+=len(y)
                vp.extend(logits.argmax(1).cpu().tolist()); vy.extend(y.cpu().tolist())
        vf=float(f1_score(vy,vp,labels=list(range(7)),average='macro',zero_division=0)); vl=vloss/vn
        history.append({'run':run_id,'seed':seed,'epoch':epoch,'train_loss':loss_sum/n,'val_loss':vl,'train_accuracy':correct/n,'val_accuracy':accuracy_score(vy,vp),'val_macro_f1':vf})
        if vf>best+1e-8 or (abs(vf-best)<=1e-8 and vl<best_loss-1e-8):
            best=vf; best_loss=vl; best_epoch=epoch; best_state=copy.deepcopy(model.state_dict()); stale=0
        else: stale+=1
        if stale>=cfg['training']['patience']: break
    model.load_state_dict(best_state)
    print(f'{run_id}: val macro F1={best:.4f} at epoch {best_epoch}',flush=True)
    return model,{'run':run_id,'seed':seed,'lr':lr,'dropout':dropout,'val_macro_f1':best,'val_loss':best_loss,'best_epoch':best_epoch},history


def tune(data,cfg,device):
    t=cfg['training']; seed=t['tuning_seed']; records=[]; histories=[]
    # Choose common learning rate using baseline; then tune dropout at that fixed rate.
    for lr in t['learning_rates']:
        _,r,h=fit(data,cfg,device,seed,lr,0.0,f'lr_{lr:g}'); r['stage']='learning_rate'; records.append(r); histories+=h
    lr=max(records,key=lambda r:(r['val_macro_f1'],-r['val_loss']))['lr']
    drop_records=[]
    for p in t['dropout_rates']:
        _,r,h=fit(data,cfg,device,seed,lr,p,f'dropout_{p:g}'); r['stage']='dropout'; records.append(r); drop_records.append(r); histories+=h
    p=max(drop_records,key=lambda r:(r['val_macro_f1'],-r['val_loss']))['dropout']
    return {'learning_rate':lr,'dropout':p},pd.DataFrame(records),histories


def entropy(p): return -(p*np.log(np.clip(p,1e-12,1))).sum(axis=-1)


def predict(model,ds,cfg,device,seed,mc=False):
    seed_all(seed); model.eval()
    if mc:
        for layer in model.modules():
            if isinstance(layer,nn.Dropout): layer.train()
    passes=cfg['inference']['mc_passes'] if mc else 1
    probs=[]; labels=[]; mi=[]; expected=[]
    if device.type=='cuda': torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        for x,y in loader(ds,cfg,seed):
            x=x.to(device)
            samples=torch.stack([model(x).softmax(dim=1) for _ in range(passes)]).cpu().numpy()
            p=samples.mean(axis=0); e=entropy(samples).mean(axis=0)
            probs.append(p); labels.append(y.numpy()); expected.append(e); mi.append(np.maximum(entropy(p)-e,0))
    if device.type=='cuda': torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    model.eval()
    p=np.concatenate(probs); y=np.concatenate(labels)
    return {'p':p,'y':y,'pred':p.argmax(axis=1),'entropy':entropy(p),'mi':np.concatenate(mi),'expected_entropy':np.concatenate(expected),'ms_per_image':elapsed/len(y)*1000}


def calibration(p,y,bins):
    confidence=p.max(axis=1); correct=(p.argmax(axis=1)==y); edges=np.linspace(0,1,bins+1)
    ids=np.clip(np.digitize(confidence,edges[1:-1]),0,bins-1); rows=[]; ece=0
    for i in range(bins):
        m=ids==i
        if m.any():
            a=float(correct[m].mean()); c=float(confidence[m].mean()); ece+=m.mean()*abs(a-c)
            rows.append((c,a,int(m.sum())))
    return float(ece),rows


def risk_curve(y,pred,score):
    order=np.argsort(score,kind='stable'); errors=(y[order]!=pred[order]).astype(float)
    n=len(y); return np.arange(1,n+1)/n,np.cumsum(errors)/np.arange(1,n+1)


def scores(pred,bins,threshold):
    p=pred['p']; y=pred['y']; yp=pred['pred']; wrong=(yp!=y).astype(int)
    ece,_=calibration(p,y,bins); coverage,risk=risk_curve(y,yp,pred['entropy']); accept=pred['entropy']<=threshold
    return {'accuracy':accuracy_score(y,yp),'macro_precision':precision_score(y,yp,labels=range(7),average='macro',zero_division=0),
      'macro_recall':recall_score(y,yp,labels=range(7),average='macro',zero_division=0),'macro_f1':f1_score(y,yp,labels=range(7),average='macro',zero_division=0),
      'balanced_accuracy':balanced_accuracy_score(y,yp),'roc_auc':roc_auc_score(y,p,multi_class='ovr',average='macro',labels=range(7)),
      'melanoma_recall':recall_score(y,yp,labels=range(7),average=None,zero_division=0)[4],
      'brier':np.mean(np.sum((p-np.eye(7)[y])**2,axis=1)),'ece':ece,'nll':log_loss(y,p,labels=range(7)),
      'mean_entropy':np.mean(pred['entropy']),'mean_mi':np.mean(pred['mi']),
      'error_detection_auc':roc_auc_score(wrong,pred['entropy']) if len(np.unique(wrong))==2 else np.nan,
      'aurc':float(risk.mean()),'coverage_at_val_threshold':float(accept.mean()),
      'risk_at_val_threshold':float(wrong[accept].mean()) if accept.any() else np.nan,'ms_per_image':pred['ms_per_image']}


def final_runs(data,cfg,device,selected,out=ROOT,variant='corrected',fingerprint=None):
    records=[]; histories=[]; predictions={}; perclass=[]
    name='dermamnist_c' if variant=='corrected' else 'dermamnist'
    for seed in cfg['training']['seeds']:
        for p,modelname,mode_list in [(0.0,'cnn',[MODES[0]]),(selected['dropout'],'mcdropout',MODES[1:])]:
            model,r,h=fit(data,cfg,device,seed,selected['learning_rate'],p,f'final_{seed}_{modelname}'); histories+=h
            torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'dropout':p,'seed':seed,'learning_rate':selected['learning_rate'],'best_epoch':r['best_epoch'],'val_macro_f1':r['val_macro_f1'],'dataset_variant':variant,'dataset_sha256':fingerprint,'class_names':CLASSES},out/'models'/f'{name}_{seed}_{modelname}.pth')
            for mode in mode_list:
                mc=mode==MODES[2]; val=predict(model,data['val'],cfg,device,seed+10000,mc)
                threshold=float(np.quantile(val['entropy'],cfg['inference']['target_coverage']))
                test=predict(model,data['test'],cfg,device,seed+20000,mc)
                result=scores(test,cfg['inference']['calibration_bins'],threshold)
                records.append({'seed':seed,'mode':mode,'threshold':threshold,'best_epoch':r['best_epoch'],**result})
                predictions[(seed,mode)]=test
                for i in range(7):
                    perclass.append({'seed':seed,'mode':mode,'label':i,'class':SHORT[i],'support':int((test['y']==i).sum()),'precision':precision_score(test['y'],test['pred'],labels=range(7),average=None,zero_division=0)[i],'recall':recall_score(test['y'],test['pred'],labels=range(7),average=None,zero_division=0)[i],'f1':f1_score(test['y'],test['pred'],labels=range(7),average=None,zero_division=0)[i]})
                slug=mode.lower().replace(' ','_'); np.savez_compressed(out/'results'/f'predictions_{seed}_{slug}.npz',**{k:v for k,v in test.items() if isinstance(v,np.ndarray)})
    return pd.DataFrame(records),pd.DataFrame(histories),pd.DataFrame(perclass),predictions


def plot_results(tuning,history,predictions,cfg,out=ROOT):
    seed=cfg['training']['seeds'][0]
    fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    for ax,stage,param in zip(axs,['learning_rate','dropout'],['lr','dropout']):
        sub=tuning[tuning.stage==stage]; ax.bar([str(v) for v in sub[param]],sub.val_macro_f1,color='#087e8b'); ax.set_title(stage.replace('_',' ').title()); ax.set_ylabel('Best validation macro F1'); ax.set_ylim(0,1)
    savefig(out/'figures/hyperparameters.png')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for run,sub in history[(history.seed==seed)&history.run.str.startswith('final')].groupby('run'):
        short='MC-trained' if run.endswith('mcdropout') else 'Baseline'
        axs[0].plot(sub.epoch,sub.train_loss,label=short+' train'); axs[0].plot(sub.epoch,sub.val_loss,linestyle='--',label=short+' val')
        axs[1].plot(sub.epoch,sub.train_accuracy,label=short+' train'); axs[1].plot(sub.epoch,sub.val_accuracy,linestyle='--',label=short+' val')
    for ax,title in zip(axs,['Weighted loss (batch-mean)','Accuracy']): ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(fontsize=7)
    savefig(out/'figures/training_curves.png')
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,mode in zip(axs,MODES):
        a=predictions[(seed,mode)]; m=confusion_matrix(a['y'],a['pred'],labels=range(7),normalize='true'); ax.imshow(m,cmap='Blues',vmin=0,vmax=1)
        for i in range(7):
            for j in range(7): ax.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if m[i,j]>.55 else 'black')
        ax.set_xticks(range(7),SHORT,rotation=45); ax.set_yticks(range(7),SHORT); ax.set_title(mode); ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    savefig(out/'figures/confusion_matrices.png')
    fig,axs=plt.subplots(1,3,figsize=(12,3.8))
    for ax,mode in zip(axs,MODES):
        a=predictions[(seed,mode)]
        for i in range(7):
            fpr,tpr,_=roc_curve(a['y']==i,a['p'][:,i]); ax.plot(fpr,tpr,label=SHORT[i],lw=1.1)
        ax.plot([0,1],[0,1],'--',color='gray'); ax.set_title(mode); ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.legend(fontsize=6)
    savefig(out/'figures/roc_curves.png')
    fig,ax=plt.subplots(figsize=(6,4.5)); ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
    for mode,color in zip(MODES,COLORS):
        a=predictions[(seed,mode)]; _,rows=calibration(a['p'],a['y'],cfg['inference']['calibration_bins']); x,y,n=np.array(rows).T; ax.plot(x,y,'o-',label=mode,color=color)
    ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8); savefig(out/'figures/calibration.png')
    fig,axs=plt.subplots(1,2,figsize=(9,4)); a=predictions[(seed,MODES[2])]; correct=a['pred']==a['y']
    for ax,metric in zip(axs,['entropy','mi']):
        for mask,label,color in [(correct,'Correct','#087e8b'),(~correct,'Incorrect','#b45309')]:
            if mask.any(): ax.hist(a[metric][mask],bins=20,density=True,alpha=.5,label=label,color=color)
        ax.set_title(metric.upper()); ax.set_ylabel('Density'); ax.legend()
    savefig(out/'figures/uncertainty.png')
    fig,ax=plt.subplots(figsize=(6,4.5))
    for mode,color in zip(MODES,COLORS):
        a=predictions[(seed,mode)]; c,r=risk_curve(a['y'],a['pred'],a['entropy']); ax.plot(c,r,label=mode,color=color)
    ax.set(xlabel='Coverage (fraction retained)',ylabel='Error among retained images',ylim=(0,1)); ax.legend(fontsize=8); savefig(out/'figures/risk_coverage.png')


def run(cfg=None,out=ROOT):
    cfg=cfg or read_config(); out=Path(out)
    for folder in ['models','results','figures']: (out/folder).mkdir(parents=True,exist_ok=True)
    status=out/'results'/'summary.json'; status.unlink(missing_ok=True)
    dev=device_for(cfg); splits,meta=load_data(cfg); overlap,dist=data_audit(splits,out)
    data=tensor_data(splits); selected,tuning,tuning_hist=tune(data,cfg,dev)
    tuning.to_csv(out/'results/tuning.csv',index=False)
    result,history,perclass,preds=final_runs(data,cfg,dev,selected,out,meta['variant'],meta['sha256'])
    result.to_csv(out/'results/test_metrics.csv',index=False); perclass.to_csv(out/'results/per_class.csv',index=False)
    pd.concat([pd.DataFrame(tuning_hist),history]).to_csv(out/'results/training_history.csv',index=False)
    agg=result.groupby('mode',sort=False).agg({c:['mean','std'] for c in result.columns if c not in ['mode','seed']})
    agg.columns=['_'.join(c) for c in agg.columns]; agg.to_csv(out/'results/aggregate.csv')
    plot_results(tuning,history,preds,cfg,out)
    summary={'status':'complete','dataset':meta,'exact_hash_overlap':overlap,'class_counts':dist.to_dict('records'),'selected':selected,'config':cfg,'metrics':{k:{c:(None if not np.isfinite(v) else float(v)) for c,v in row.items()} for k,row in agg.to_dict('index').items()},'tuning':tuning.to_dict('records'),'software':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'hardware':{'device':str(dev),'name':torch.cuda.get_device_name(dev) if dev.type=='cuda' else platform.processor() or platform.machine(),'cpu_threads':torch.get_num_threads()},'figure_seed':cfg['training']['seeds'][0]}
    status.write_text(json.dumps(summary,indent=2,allow_nan=False)); print(agg.round(4).to_string()); return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--config',default=str(ROOT/'config.yaml')); args=parser.parse_args()
    run(read_config(args.config))
