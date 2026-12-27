import os, sys, time, random, json
import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.join(BASE_DIR,'student_package')
OUT=BASE_DIR
SEEDS=[42,123,2026]
EPOCHS=35
POWER=0.75
torch.set_num_threads(1)

train_df=pd.read_csv(ROOT+'/train.csv')
sub=pd.read_csv(ROOT+'/sample_submission.csv')
y=train_df.label.values.astype(int)
train=np.stack([np.asarray(Image.open(f"{ROOT}/train/{i}.png").convert('RGB')) for i in train_df.image_id]).astype(np.float32)/255.0
test=np.stack([np.asarray(Image.open(f"{ROOT}/test/{i}.png").convert('RGB')) for i in sub.image_id]).astype(np.float32)/255.0
mean=train.mean((0,1,2),keepdims=True)
std=train.std((0,1,2),keepdims=True)+1e-6
train=(train-mean)/std
test=(test-mean)/std
X=torch.tensor(train.transpose(0,3,1,2),dtype=torch.float32)
Xt=torch.tensor(test.transpose(0,3,1,2),dtype=torch.float32)
yt=torch.tensor(y,dtype=torch.long)

class BasicBlock(nn.Module):
    def __init__(self,in_ch,out_ch,stride=1):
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
        return F.relu(out+self.shortcut(x),inplace=True)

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

def augment(x):
    b=x.size(0)
    pad=F.pad(x,(4,4,4,4),mode='reflect')
    tops=torch.randint(0,9,(b,)); lefts=torch.randint(0,9,(b,))
    x=torch.stack([pad[i,:,tops[i]:tops[i]+32,lefts[i]:lefts[i]+32] for i in range(b)])
    flip=torch.rand(b)<0.5
    x[flip]=x[flip].flip(-1)
    contrast=0.95+0.10*torch.rand(b,1,1,1)
    shift=-0.05+0.10*torch.rand(b,3,1,1)
    mean_x=x.mean((2,3),keepdim=True)
    x=(x-mean_x)*contrast+mean_x+shift
    cut=torch.rand(b)<0.35
    for i in torch.where(cut)[0].tolist():
        yy=int(torch.randint(0,25,(1,))); xx=int(torch.randint(0,25,(1,)))
        x[i,:,yy:yy+8,xx:xx+8]=0
    return x

counts=np.bincount(y,minlength=10)
sample_w=(counts.mean()/np.maximum(counts,1))**POWER
probs=sample_w[y]; probs=probs/probs.sum()
all_probs=[]
logs=[]
for seed in SEEDS:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=SmallResNet()
    criterion=nn.CrossEntropyLoss(label_smoothing=0.04)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    t0=time.time()
    for ep in range(1,EPOCHS+1):
        model.train()
        ids=np.random.choice(np.arange(len(y)),size=len(y),replace=True,p=probs)
        for batch in torch.tensor(ids,dtype=torch.long).split(64):
            xb=augment(X[batch].clone()); yb=yt[batch]
            opt.zero_grad(set_to_none=True)
            logits=model(xb); loss=criterion(logits,yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        p1=torch.softmax(model(Xt),dim=1)
        p2=torch.softmax(model(Xt.flip(-1)),dim=1)
        p=((p1+p2)/2).cpu().numpy()
    all_probs.append(p)
    model_path=f'{OUT}/resnet_v2_seed{seed}_epoch{EPOCHS}.pth'
    torch.save({'state_dict':model.state_dict(),'mean':mean,'std':std,'seed':seed,'epochs':EPOCHS,'sampler_power':POWER},model_path)
    np.save(f'{OUT}/resnet_v2_test_probs_seed{seed}.npy',p)
    log={'seed':seed,'epochs':EPOCHS,'sampler_power':POWER,'elapsed_sec':time.time()-t0,'mean_confidence':float(p.max(1).mean())}
    logs.append(log)
    print(log,flush=True)

ensemble=np.mean(np.stack(all_probs),axis=0)
pred=ensemble.argmax(1)
sub_out=sub.copy(); sub_out['label']=pred
sub_out.to_csv(f'{OUT}/submission_candidate_v2.csv',index=False)
classes=pd.read_csv(ROOT+'/classes.csv').sort_values('label')['class'].tolist()
detailed=pd.DataFrame({'image_id':sub.image_id,'pred_label':pred,'pred_class':[classes[i] for i in pred],'confidence':ensemble.max(1)})
for c in range(10): detailed[f'prob_{c}']=ensemble[:,c]
detailed.to_csv(f'{OUT}/test_predictions_detailed_v2.csv',index=False)
with open(f'{OUT}/resnet_v2_training_log.json','w') as f: json.dump({'models':logs,'epochs':EPOCHS,'sampler_power':POWER,'test_prediction_counts':pd.Series(pred).value_counts().sort_index().to_dict()},f,indent=2)
print({'ensemble_test_count':len(pred),'prediction_distribution':pd.Series(pred).value_counts().sort_index().to_dict(),'mean_confidence':float(ensemble.max(1).mean())},flush=True)
