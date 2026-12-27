import os, random, time, json, copy, sys
import numpy as np, pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.join(BASE_DIR,'student_package')
OUT=BASE_DIR
SEED=42
EPOCHS=int(sys.argv[1]) if len(sys.argv)>1 else 45
POWERS=[float(x) for x in sys.argv[2:]] if len(sys.argv)>2 else [0.5,1.0]
torch.set_num_threads(1)

df=pd.read_csv(ROOT+'/train.csv')
y=df.label.values.astype(int)
imgs=np.stack([np.asarray(Image.open(f"{ROOT}/train/{i}.png").convert('RGB')) for i in df.image_id]).astype(np.float32)/255.0

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(in_ch,out_ch,3,stride=stride,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(out_ch)
        self.conv2=nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False)
        self.bn2=nn.BatchNorm2d(out_ch)
        if stride!=1 or in_ch!=out_ch:
            self.shortcut=nn.Sequential(nn.Conv2d(in_ch,out_ch,1,stride=stride,bias=False),nn.BatchNorm2d(out_ch))
        else: self.shortcut=nn.Identity()
    def forward(self,x):
        out=F.relu(self.bn1(self.conv1(x)),inplace=True)
        out=self.bn2(self.conv2(out))
        out=out+self.shortcut(x)
        return F.relu(out,inplace=True)

class SmallResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.layer1=nn.Sequential(BasicBlock(32,32))
        self.layer2=nn.Sequential(BasicBlock(32,64,2))
        self.layer3=nn.Sequential(BasicBlock(64,128,2))
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(0.25),nn.Linear(128,10))
    def forward(self,x):
        x=self.stem(x); x=self.layer1(x); x=self.layer2(x); x=self.layer3(x)
        return self.head(self.pool(x))

def aug(x):
    # x is normalized; reflection crop and flip are geometry-preserving for CIFAR-like images.
    b=x.size(0)
    pad=F.pad(x,(4,4,4,4),mode='reflect')
    tops=torch.randint(0,9,(b,)); lefts=torch.randint(0,9,(b,))
    x=torch.stack([pad[i,:,tops[i]:tops[i]+32,lefts[i]:lefts[i]+32] for i in range(b)])
    flip=torch.rand(b)<0.5
    x[flip]=x[flip].flip(-1)
    # Mild per-image brightness/contrast perturbation in normalized space.
    contrast=0.95+0.10*torch.rand(b,1,1,1)
    shift=-0.05+0.10*torch.rand(b,3,1,1)
    mean=x.mean((2,3),keepdim=True)
    x=(x-mean)*contrast+mean+shift
    # Random cutout (small square), applied to half of images.
    cut=torch.rand(b)<0.35
    for i in torch.where(cut)[0].tolist():
        yy=int(torch.randint(0,25,(1,))); xx=int(torch.randint(0,25,(1,)))
        x[i,:,yy:yy+8,xx:xx+8]=0
    return x

splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(imgs,y))
all_results=[]
for power in POWERS:
    oof_by_epoch={e:np.full(len(y),-1,dtype=int) for e in [15,25,EPOCHS]}
    oof_prob_by_epoch={e:np.zeros((len(y),10),dtype=np.float32) for e in [15,25,EPOCHS]}
    fold_logs=[]
    t0=time.time()
    for fold,(tr,va) in enumerate(splits,1):
        seed=SEED+fold*13+int(power*100)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        # Compute normalization from this fold's training partition only.
        mean=imgs[tr].mean((0,1,2),keepdims=True)
        std=imgs[tr].std((0,1,2),keepdims=True)+1e-6
        norm=(imgs-mean)/std
        X=torch.tensor(norm.transpose(0,3,1,2),dtype=torch.float32)
        yt=torch.tensor(y,dtype=torch.long)
        counts=np.bincount(y[tr],minlength=10)
        sample_w=(counts.mean()/np.maximum(counts,1))**power
        probs=sample_w[y[tr]]; probs=probs/probs.sum()
        model=SmallResNet()
        criterion=nn.CrossEntropyLoss(label_smoothing=0.04)
        opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.01)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
        fold_snap={}
        for ep in range(1,EPOCHS+1):
            model.train()
            ids=np.random.choice(tr,size=len(tr),replace=True,p=probs)
            for batch in torch.tensor(ids,dtype=torch.long).split(64):
                xb=aug(X[batch].clone()); yb=yt[batch]
                opt.zero_grad(set_to_none=True)
                logits=model(xb); loss=criterion(logits,yb)
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
            sched.step()
            if ep in oof_by_epoch:
                model.eval()
                with torch.no_grad():
                    logits=model(X[va]); prob=torch.softmax(logits,dim=1).cpu().numpy()
                pred=prob.argmax(1)
                oof_by_epoch[ep][va]=pred
                oof_prob_by_epoch[ep][va]=prob
                fold_snap[ep]={'macro_f1':float(f1_score(y[va],pred,average='macro',zero_division=0)), 'accuracy':float(accuracy_score(y[va],pred))}
        fold_logs.append({'fold':fold,'train_n':len(tr),'val_n':len(va),'metrics':fold_snap})
        print(f"power={power} fold={fold}/5 finished {time.time()-t0:.1f}s",flush=True)
    for ep in oof_by_epoch:
        valid=oof_by_epoch[ep]>=0
        mf=float(f1_score(y[valid],oof_by_epoch[ep][valid],average='macro',zero_division=0))
        acc=float(accuracy_score(y[valid],oof_by_epoch[ep][valid]))
        out=f'{OUT}/resnet_oof_power{power}_epoch{ep}.csv'
        pd.DataFrame({'image_id':df.image_id[valid].values,'true':y[valid],'pred':oof_by_epoch[ep][valid]}).to_csv(out,index=False)
        np.save(f'{OUT}/resnet_oof_probs_power{power}_epoch{ep}.npy',oof_prob_by_epoch[ep][valid])
        all_results.append({'power':power,'epoch':ep,'oof_macro_f1':mf,'oof_accuracy':acc,'per_class_f1':f1_score(y[valid],oof_by_epoch[ep][valid],average=None,zero_division=0).round(4).tolist()})
    with open(f'{OUT}/resnet_cv_power{power}.json','w') as f: json.dump({'power':power,'epochs':EPOCHS,'folds':fold_logs},f,indent=2)
    print('POWER SUMMARY',power,[r for r in all_results if r['power']==power],flush=True)
with open(f'{OUT}/resnet_cv_summary.json','w') as f: json.dump(all_results,f,indent=2)
print('FINAL SUMMARY',json.dumps(all_results),flush=True)
