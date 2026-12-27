from nn import *
from adaptive import af
import pandas as pd
x=np.load(P/'test_x.npy');c=np.load('adaptive_coef.npy');M=np.load('nn_model.npz');w=[M[f'w{j}'] for j in range(6)]
qp=[];npred=[];features=[]
for i in range(0,len(x),170):
 xx=x[i:i+170];j=np.tile(np.arange(72,168),(len(xx),1))
 q=af(xx,j)@c[:-1]+c[-1]
 f=nf(xx,j);z=(f.reshape(-1,f.shape[-1])-M['mean'])/M['std']
 p=(forward(z,w)[0].ravel()+z@M['coef']+M['intercept']).reshape(-1,96)*10+37
 qp.append(q);npred.append(p);features.append(f)
 if i%850==0:print('prediction',i,flush=True)
np.save('test_adaptive.npy',np.concatenate(qp));np.save('test_nn.npy',np.concatenate(npred));np.save('test_nf.npy',np.concatenate(features))
print('done',flush=True)
