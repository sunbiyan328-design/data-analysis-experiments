from nn import *
from adaptive import af
def both(x,js,c):
 F=[];Q=[]
 for i in range(0,len(x),180):
  xx=x[i:i+180];j=js[i:i+180];z=af(xx,j)@c[:-1]+c[-1]
  f=nf(xx,j)
  # add predicted temperature for interaction with dynamic states
  f=np.concatenate([f,(z[:,:,None]-37)/10],axis=-1)
  F.append(f);Q.append(z)
  if i%1800==0:print('features',i,'/',len(x),flush=True)
 return np.concatenate(F),np.concatenate(Q)
def train_res(F,Y,V,Yv,skip,sv,seed=773,epochs=45):
 rng=np.random.default_rng(seed);mean=F.mean(0);std=F.std(0)+.001;F=(F-mean)/std;V=(V-mean)/std
 Y=Y-skip;Yv=Yv-sv;n=F.shape[1];H=160;K=80
 w=[(rng.standard_normal((n,H))*np.sqrt(2/n)).astype(np.float32),np.zeros(H,np.float32),(rng.standard_normal((H,K))*np.sqrt(2/H)).astype(np.float32),np.zeros(K,np.float32),(rng.standard_normal((K,1))*.005).astype(np.float32),np.zeros(1,np.float32)]
 m=[np.zeros_like(v) for v in w];s=[np.zeros_like(v) for v in w];step=0;best=1e9
 for ep in range(epochs):
  idx=rng.permutation(len(F));lr=.001*(.2+.8*(1+np.cos(np.pi*ep/epochs))/2)
  for i in range(0,len(F),1024):
   ix=idx[i:i+1024];x=F[ix];y=Y[ix,None];p,a,h,b,k=forward(x,w);r=p-y
   d=r/np.sqrt(r*r+.003**2)/len(ix);g4=k.T@d;g5=d.sum(0);db=(d@w[4].T)*np.where(b>0,1,.1).astype(np.float32);g2=h.T@db;g3=db.sum(0);da=(db@w[2].T)*np.where(a>0,1,.1).astype(np.float32);g0=x.T@da;g1=da.sum(0);g=[g0,g1,g2,g3,g4,g5];step+=1
   for j in range(6):
    m[j]*=.9;m[j]+=.1*g[j];s[j]*=.999;s[j]+=.001*g[j]**2
    w[j]-=lr*(m[j]/(1-.9**step))/(np.sqrt(s[j]/(1-.999**step))+1e-7)
  p=forward(V,w)[0].ravel();err=np.mean(abs(p-Yv))*10
  if ep%3==0:print('res epoch',ep,'mae',err,flush=True)
  if err<best:
   best=err;np.savez('res_nn_model.npz',mean=mean,std=std,**{f'w{j}':a for j,a in enumerate(w)})
   np.save('res_nn_val.npy',(p+sv)*10+37)
 print('best',best,flush=True)
if __name__=='__main__':
 x=np.load(P/'train_x.npy');y=(np.load(P/'train_y.npy')-37)/10
 rng=np.random.default_rng(42);idx=rng.permutation(len(x));va=idx[:1000];tr=idx[1000:]
 D=np.load('adaptive_fit.npz');G=D['G'];B=D['B'];c=solve(G+np.diag(np.r_[np.full(len(B)-1,.02),0]),B,assume_a='pos');np.save('adaptive_coef.npy',c);del G,B,D
 j=72+np.arange(0,96,6)+rng.integers(0,6,(len(tr),16));jv=np.tile(np.arange(72,168),(len(va),1))
 F,Q=both(x[tr],j,c);V,S=both(x[va],jv,c)
 train_res(F.reshape(-1,F.shape[-1]),y[tr[:,None],j-72].ravel(),V.reshape(-1,V.shape[-1]),y[va].ravel(),((Q-37)/10).ravel().astype(np.float32),((S-37)/10).ravel().astype(np.float32),epochs=36)
