from physical import run
from optimize import *
def dyn2(a,r,init=True):
 z=np.empty_like(a)
 z[:,0]=a[:,0] if init else a[:,0]*(1-r[:,0])
 for j in range(1,a.shape[1]):z[:,j]=r[:,j]*z[:,j-1]+(1-r[:,j])*a[:,j]
 return z
def af(x,js):
 n=len(x);x=x.copy();m=x[:,:,4:5]
 for j in range(1,168):m[:,j]=np.where(m[:,j]==0,m[:,j-1],m[:,j])
 u=x[:,:,[0,1,2,3,5]];I=np.arange(n)[:,None];f=[]
 def add(z):f.append(z[I,js].astype(np.float32))
 # forcing basis contains specific lag response and cross interactions
 q=poly(u,2);l4=shift(u[:,:,:1],4);l16=shift(u[:,:,:1],16)
 b=np.concatenate([q,m,q*m,np.tanh(u),u**3,np.abs(u),np.tanh(u)*m,l4,l16,np.tanh(l4),np.tanh(l16),l4**2,l16**2,l4*m,l16*m],axis=-1)
 # exact adaptive recurrence, normalized by constant decay (not the instantaneous decay)
 c=u[:,:,1:2];l=u[:,:,:1]
 z1=np.tanh(c);z2=np.tanh(l)
 for t in [6,12,22,40,70]:
  base=np.float32(np.exp(-1/t))
  for k,k2,k3 in [(0,0,0),(-.024,.012,0),(-.045,.02,0),(-.035,.015,.012)]:
   r=np.clip(base+k*z1+k2*z2+k3*m,.55,.996).astype(np.float32)
   z=dyn2(b*(1-base)/(1-r),r)
   add(z)
   if t in [12,22,40] and k<0:add(z[:,:,:21]*m)
 # slower thermal state cross interaction and explicit non-smoothed delay
 for t in [4,15,35,70]:
  z=smooth(u,t);w=smooth(m,t);g=np.concatenate([z,w],axis=-1)
  a=np.concatenate([poly(g,2),z*u,z*m,u*w,z*w,l4*z,l16*z],axis=-1)
  add(a)
  for tau in [8,25]:add(smooth(a,tau))
 for lag in [0,1,2,4,6,8,12,16,18,24,36,48,60,72]:
  z=shift(u,lag);add(z);add(z*z)
 for t in [12,35,80]:
  e=np.exp(-np.arange(168,dtype=np.float32)/t)[None,:,None]
  add(np.broadcast_to(x[:,:1,:],x.shape)*e);add(np.broadcast_to(e,(n,168,1)))
 return np.concatenate(f,axis=-1)
if __name__=='__main__':
 x=np.load(P/'train_x.npy');y=np.load(P/'train_y.npy');idx=np.random.default_rng(42).permutation(len(x));tr=idx[1000:];va=idx[:1000]
 G,B,V=run(x,y,tr,va,af,steps=12)
 np.savez('adaptive_fit.npz',G=G,B=B,V=V)
 for alpha in [0.2,1,5,25,100]:
  c=solve(G+np.diag(np.r_[np.full(len(B)-1,alpha),0]),B,assume_a='pos')
  p=V@c[:-1]+c[-1]
  print('alpha',alpha,'MAE',np.mean(abs(p-y[va])),flush=True)
  if alpha==1:np.save('adaptive_pred.npy',p)
