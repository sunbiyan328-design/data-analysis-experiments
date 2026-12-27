from optimize import *
from adaptive import dyn2
from sklearn.linear_model import Ridge
import time
def nf(x,js):
 n=len(x);x=x.copy();m=x[:,:,4:5]
 for j in range(1,168):m[:,j]=np.where(m[:,j]==0,m[:,j-1],m[:,j])
 u=x[:,:,[0,1,2,3,5]];I=np.arange(n)[:,None];f=[]
 def add(z):f.append(z[I,js].astype(np.float32))
 # sufficient thermal states
 q=np.concatenate([u,u*u,np.tanh(u),m,u*m],axis=-1)
 add(q)
 for t in [4,10,22,45,90]:add(smooth(q,t))
 for lag in [1,4,8,16,24,36,48,72]:
  z=shift(u,lag);add(z)
  if lag in [4,16]:
   for t in [8,22,45]:add(smooth(np.concatenate([z,np.tanh(z),z*z],axis=-1),t))
 l4=shift(u[:,:,:1],4);l16=shift(u[:,:,:1],16)
 b=np.concatenate([q,l4,l16,np.tanh(l4),np.tanh(l16)],axis=-1)
 z1=np.tanh(u[:,:,1:2]);z2=np.tanh(u[:,:,:1])
 for t in [12,22,40]:
  base=np.float32(np.exp(-1/t))
  for k,k2 in [(-.024,.012),(-.045,.02)]:
   r=np.clip(base+k*z1+k2*z2,.55,.996).astype(np.float32)
   add(dyn2(b*(1-base)/(1-r),r))
 for t in [12,35,80]:
  e=np.exp(-np.arange(168,dtype=np.float32)/t)[None,:,None]
  add(np.broadcast_to(x[:,:1,:],x.shape)*e);add(np.broadcast_to(e,(n,168,1)))
 return np.concatenate(f,axis=-1)
def mat(x,js):
 return np.concatenate([nf(x[i:i+320],js[i:i+320]) for i in range(0,len(x),320)])
def forward(X,w):
 a=X@w[0]+w[1];h=np.maximum(a,0)+.1*np.minimum(a,0);b=h@w[2]+w[3];k=np.maximum(b,0)+.1*np.minimum(b,0);p=k@w[4]+w[5];return p,a,h,b,k
def train(F,Y,V,Yv,seed=123,epochs=60):
 rng=np.random.default_rng(seed)
 mean=F.mean(0);std=F.std(0)+.001;F=(F-mean)/std;V=(V-mean)/std
 # learn ridge skip + nonlinear residual
 model=Ridge(alpha=10).fit(F,Y)
 skip=model.predict(F);sv=model.predict(V);Y=Y-skip;Yv=Yv-sv
 n=F.shape[1];H=128;K=64
 w=[(rng.standard_normal((n,H))*np.sqrt(2/n)).astype(np.float32),np.zeros(H,np.float32),(rng.standard_normal((H,K))*np.sqrt(2/H)).astype(np.float32),np.zeros(K,np.float32),(rng.standard_normal((K,1))*.015).astype(np.float32),np.zeros(1,np.float32)]
 m=[np.zeros_like(v) for v in w];s=[np.zeros_like(v) for v in w];step=0;best=1e9
 for ep in range(epochs):
  idx=rng.permutation(len(F))
  lr=.0015*(.3+.7*(1+np.cos(np.pi*ep/epochs))/2)
  for i in range(0,len(F),1024):
   ix=idx[i:i+1024];x=F[ix];y=Y[ix,None];p,a,h,b,k=forward(x,w);r=p-y
   d=r/np.sqrt(r*r+.003**2)/len(ix)
   g4=k.T@d;g5=d.sum(0);db=(d@w[4].T)*np.where(b>0,1,.1).astype(np.float32);g2=h.T@db;g3=db.sum(0);da=(db@w[2].T)*np.where(a>0,1,.1).astype(np.float32);g0=x.T@da;g1=da.sum(0);g=[g0,g1,g2,g3,g4,g5];step+=1
   for j in range(6):
    m[j]*=.9;m[j]+=.1*g[j];s[j]*=.999;s[j]+=.001*g[j]**2
    w[j]-=lr*(m[j]/(1-.9**step))/(np.sqrt(s[j]/(1-.999**step))+1e-7)
  p=forward(V,w)[0].ravel();err=np.mean(abs(p-Yv))*10
  if ep%3==0:print('epoch',ep,'mae',err,flush=True)
  if err<best:
   best=err
   np.savez('nn_model.npz',mean=mean,std=std,coef=model.coef_,intercept=model.intercept_,**{f'w{j}':a for j,a in enumerate(w)})
   np.save('nn_val.npy',(p+sv)*10+37)
 print('best',best,flush=True)
if __name__=='__main__':
 x=np.load(P/'train_x.npy');y=(np.load(P/'train_y.npy')-37)/10
 rng=np.random.default_rng(42);idx=rng.permutation(len(x));va=idx[:1000];tr=idx[1000:]
 j=72+np.arange(0,96,4)+rng.integers(0,4,(len(tr),24));jv=np.tile(np.arange(72,168),(len(va),1))
 F=mat(x[tr],j);V=mat(x[va],jv);print('features',F.shape,flush=True)
 train(F.reshape(-1,F.shape[-1]),y[tr[:,None],j-72].ravel(),V.reshape(-1,V.shape[-1]),y[va].ravel(),epochs=45)
