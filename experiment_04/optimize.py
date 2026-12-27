import numpy as np
from scipy.signal import lfilter
from scipy.linalg import solve
from sklearn.preprocessing import PolynomialFeatures
from pathlib import Path
P=Path('data/学生包')
def smooth(a,t,init=True):
 r=np.float32(np.exp(-1/t))
 b=np.array([1-r],np.float32);den=np.array([1,-r],np.float32)
 return lfilter(b,den,a,axis=1,zi=a[:,:1]*r)[0] if init else lfilter(b,den,a,axis=1)
def dyn(a,mode,tlo,thi,init=True):
 rlo=np.float32(np.exp(-1/tlo));rhi=np.float32(np.exp(-1/thi))
 r=np.where(mode>0,rhi,rlo)
 z=np.empty_like(a);z[:,0]=a[:,0] if init else a[:,0]*(1-r[:,0])
 for j in range(1,a.shape[1]): z[:,j]=r[:,j]*z[:,j-1]+(1-r[:,j])*a[:,j]
 return z
def poly(a,d=2):
 return PolynomialFeatures(d,include_bias=False).fit_transform(a.reshape(-1,a.shape[-1])).reshape(*a.shape[:2],-1)
def shift(a,l):
 if l==0:return a
 return np.concatenate([np.repeat(a[:,:1],l,axis=1),a[:,:-l]],axis=1)
def feats(x,js):
 n=len(x);x=x.copy();m=x[:,:,4:5]
 for j in range(1,168):m[:,j]=np.where(m[:,j]==0,m[:,j-1],m[:,j])
 u=x[:,:,[0,1,2,3,5]]; I=np.arange(n)[:,None];fs=[]
 def add(a):fs.append(a[I,js].astype('float32',copy=False))
 # flexible static transform
 q=poly(u,2);non=np.concatenate([q,u**3,np.abs(u),np.tanh(u),np.maximum(u-0.75,0),np.maximum(-u-0.75,0)],axis=2)
 a=np.concatenate([non,m,non*m],axis=-1)
 add(a)
 for t in [2,6,14,28,55,100]:
  add(smooth(a,t))
 # dynamic thermal memory under regime-dependent decay
 for lo,hi in [(8,20),(20,8),(15,45),(45,15),(30,70),(70,30),(5,40),(40,5)]:
  z=dyn(np.concatenate([q,m,q*m],axis=-1),m,lo,hi)
  add(z);add(z*m)
 # local and delayed input effects
 for lag in [6,12,15,18,21,24,30,36,48,60,72]:
  z=shift(q,lag)
  add(z)
  if lag in [12,18,24,36,48,72]:
   add(smooth(np.concatenate([z,m*z],axis=-1),12))
 # interactions of latent smoothed states
 for t in [6,18,45]:
  z=smooth(u,t);w=smooth(m,t);g=np.concatenate([z,w],axis=2)
  a=np.concatenate([poly(g,2),z*u,z*m,u*w,z*w],axis=-1)
  add(a)
  for tau in [10,32]:add(smooth(a,tau))
 # initial conditions
 init=np.broadcast_to(x[:,:1,:],x.shape)
 for t in [12,35,80]:
  e=np.exp(-np.arange(168,dtype=np.float32)/t)[None,:,None]
  add(init*e);add(np.broadcast_to(e,(n,168,1)))
 return np.concatenate(fs,axis=-1)
def prep(x,y,tr,va,seed=42):
 rng=np.random.default_rng(seed);jtr=72+np.arange(0,96,6)+rng.integers(0,6,(len(tr),16))
 jva=np.tile(np.arange(72,168),(len(va),1))
 G=B=None
 for i in range(0,len(tr),250):
  idx=tr[i:i+250];j=jtr[i:i+250];f=feats(x[idx],j);n=f.shape[-1]
  a=np.ones((len(idx)*j.shape[1],n+1));a[:,:n]=f.reshape(-1,n)
  v=y[idx[:,None],j-72].ravel()
  if G is None:G=np.zeros((n+1,n+1));B=np.zeros(n+1);print('features',n,flush=True)
  G+=a.T@a;B+=a.T@v
  if i%2500==0:print('train',i,flush=True)
 V=np.concatenate([feats(x[va[i:i+200]],jva[i:i+200]) for i in range(0,len(va),200)])
 return G,B,V
if __name__=='__main__':
 x=np.load(P/'train_x.npy');y=np.load(P/'train_y.npy');idx=np.random.default_rng(42).permutation(len(x));tr=idx[1000:];va=idx[:1000]
 G,B,V=prep(x,y,tr,va)
 np.savez('fit.npz',G=G,B=B,V=V)
 for alpha in [0.2,1,5,25,100]:
  c=solve(G+np.diag(np.r_[np.full(len(B)-1,alpha),0]),B,assume_a='pos')
  p=V@c[:-1]+c[-1]
  print('alpha',alpha,'MAE',np.mean(abs(p-y[va])),flush=True)
  if alpha==1:np.save('val_pred.npy',p)
