import numpy as np,pandas as pd
from nn import forward
from pathlib import Path
y=np.load('data/学生包/train_y.npy')[np.random.default_rng(42).permutation(13673)[:1000]]
a=np.load('adaptive_exact_val.npy');b=np.load('nn_val.npy').reshape(-1,96);c=np.load('res_nn_val.npy').reshape(-1,96)
wgt=[.1,.4,.5]
print('validation MAE',np.mean(abs(wgt[0]*a+wgt[1]*b+wgt[2]*c-y)),flush=True)
a=np.load('test_adaptive.npy');b=np.load('test_nn.npy');f=np.load('test_nf.npy',mmap_mode='r')
R=np.load('res_nn_model.npz');w=[R[f'w{i}'] for i in range(6)];out=[]
for i in range(0,len(a),180):
 q=a[i:i+180];v=np.concatenate([f[i:i+180],((q-37)/10)[:,:,None]],axis=-1).astype(np.float32)
 z=(v.reshape(-1,v.shape[-1])-R['mean'])/R['std']
 p=forward(z,w)[0].reshape(-1,96)*10+q
 out.append(p)
c=np.concatenate(out)
pred=wgt[0]*a+wgt[1]*b+wgt[2]*c
template=pd.read_csv('data/学生包/sample_submission.csv')
assert pred.shape==(3389,96) and np.isfinite(pred).all()
d=pd.DataFrame(pred,columns=template.columns[1:]);d.insert(0,'sample_id',template['sample_id'])
d.to_csv('submission_v2.csv',index=False,encoding='utf-8',float_format='%.6f')
check=pd.read_csv('submission_v2.csv')
assert check.shape==(3389,97) and check.columns.equals(template.columns) and np.array_equal(check.sample_id,np.arange(3389)) and np.isfinite(check.iloc[:,1:].to_numpy()).all()
print('verified',check.shape, pred.size,flush=True)
