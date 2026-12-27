from optimize import *
def pf(x,js):
 n=len(x);x=x.copy();m=x[:,:,4:5]
 for j in range(1,168):m[:,j]=np.where(m[:,j]==0,m[:,j-1],m[:,j])
 u=x[:,:,[0,1,2,3,5]];I=np.arange(n)[:,None];f=[]
 def add(a):f.append(a[I,js].astype(np.float32,copy=False))
 # special load signal delays identified from training only
 p=poly(u,3)
 transforms=np.concatenate([u,np.square(u),u**3,np.abs(u),np.tanh(u),np.maximum(u,0),np.maximum(u-.8,0),np.maximum(-u-.8,0)],axis=-1)
 a=np.concatenate([p,m,p[:,:,:20]*m,transforms,transforms*m],axis=-1)
 # fixed, nonuniform thermal time constants
 for t in [1,3,7,12,20,32,55,90]:
  add(smooth(a,t))
 # separate direct nonlinear effects and explicit lag filters
 q=np.concatenate([u,u**2,np.abs(u),np.tanh(u),m],axis=-1)
 for l in [1,2,3,4,5,6,8,10,12,14,15,16,17,18,19,20,21,24,28,32,36,48,60,72]:
  z=shift(q,l)
  add(z)
  if l in [1,4,8,12,16,18,20,24,36,48,72]:
   b=np.concatenate([z,z*m],axis=-1)
   for t in [8,20,40]: add(smooth(b,t))
 # input/cross products at 4 and 16 steps are filtered from these precise lag features
 for l in [1,4,16]:
  r=shift(u,l)
  aa=np.concatenate([poly(r,2),r*u,r*m,shift(m,l)*u],axis=-1)
  for t in [4,12,24,45]:add(smooth(aa,t))
 # other mode-dependent recurrence and nonlinear state
 for lo,hi in [(10,25),(25,10),(18,40),(40,18),(30,60),(60,30)]:
  q=poly(u,2);z=dyn(np.concatenate([q,m,q*m],axis=-1),m,lo,hi)
  add(z)
 for t in [5,16,40]:
  z=smooth(u,t);w=smooth(m,t);g=np.concatenate([z,w],axis=-1)
  a=np.concatenate([poly(g,2),z*u,z*m,u*w,z*w],axis=-1)
  add(a)
  for tau in [8,24,60]:add(smooth(a,tau))
 # time since change / initial decay
 for t in [12,35,80]:
  e=np.exp(-np.arange(168,dtype=np.float32)/t)[None,:,None]
  add(np.broadcast_to(x[:,:1,:],x.shape)*e);add(np.broadcast_to(e,(n,168,1)))
 return np.concatenate(f,axis=-1)
def run(x,y,tr,va,feature=pf,seed=42,steps=16):
 rng=np.random.default_rng(seed);stride=96//steps;jtr=72+np.arange(0,96,stride)+rng.integers(0,stride,(len(tr),steps))
 jva=np.tile(np.arange(72,168),(len(va),1))
 G=B=None
 for i in range(0,len(tr),220):
  idx=tr[i:i+220];j=jtr[i:i+220];f=feature(x[idx],j);n=f.shape[-1];a=np.ones((len(idx)*j.shape[1],n+1));a[:,:n]=f.reshape(-1,n)
  v=y[idx[:,None],j-72].ravel()
  if G is None:G=np.zeros((n+1,n+1));B=np.zeros(n+1);print('features',n,flush=True)
  G+=a.T@a;B+=a.T@v
  if i%2200==0:print('train',i,flush=True)
 V=np.concatenate([feature(x[va[i:i+140]],jva[i:i+140]) for i in range(0,len(va),140)]) if len(va) else None
 return G,B,V
if __name__=='__main__':
 x=np.load(P/'train_x.npy');y=np.load(P/'train_y.npy');idx=np.random.default_rng(42).permutation(len(x));tr=idx[1000:];va=idx[:1000]
 G,B,V=run(x,y,tr,va)
 np.savez('physical_fit.npz',G=G,B=B,V=V)
 for alpha in [0.2,1,5,25,100]:
  c=solve(G+np.diag(np.r_[np.full(len(B)-1,alpha),0]),B,assume_a='pos')
  p=V@c[:-1]+c[-1]
  print('alpha',alpha,'MAE',np.mean(abs(p-y[va])),flush=True)
  if alpha==1:np.save('physical_pred.npy',p)
