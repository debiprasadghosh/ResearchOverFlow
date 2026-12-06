"""Run with Python 3 and NumPy. Serial simulation. No timing claims."""
import numpy as np
N=16
policies={'full':([range(4)],1),'one':([(0,1)],1),'mean':([(0,1),(2,3)],.5),'signed':([(0,1),(2,3)],1),'sparse':([(1,2),(3,)],1),'union':([(1,2,3)],1)}
def run(seed,mode,lr=.025):
 r=np.random.default_rng(seed)
 X=r.normal(size=(640,4));Y=np.tanh(X@r.normal(size=(4,4))*.6)
 W=r.normal(size=(N,4,4))*.1
 def forward(x):
  a=[];v=[]
  for j in range(N):
   a.append(sum(v[j-(j&-j):j]) if j else x)
   v.append(np.tanh(a[j]@W[j]))
  return np.array(a),np.array(v)
 errors=[]
 for t in range(200):
  idx=r.integers(512,size=32);a,v=forward(X[idx]);g=(v.sum(0)-Y[idx])/32
  def grad(policy):
   masks,c=policies[policy]
   base=np.broadcast_to(g,v.shape);z=base.copy()
   for keep in masks:
    h=base.copy()
    for j in range(N-1,0,-1):
     w=j&-j
     if w.bit_length()-1 in keep:
      h[j-w:j]+=(h[j]*(1-v[j]**2))@W[j].T
    z+=c*(h-base)
   return a.transpose(0,2,1)@(z*(1-v*v))
  D=grad(mode if t<120 else 'full')
  if t in (0,39,79,119):
   G=grad('full');errors.append(np.linalg.norm(D-G)/np.linalg.norm(G))
   if t==0 and mode=='signed':assert np.allclose(D,2*grad('mean')-a.transpose(0,2,1)@(g*(1-v*v)))
  W-=lr*D
  if t==119:early=.5*np.sum((forward(X[512:])[1].sum(0)-Y[512:])**2)/128
 return errors[0],np.mean(errors),early,.5*np.sum((forward(X[512:])[1].sum(0)-Y[512:])**2)/128
if __name__=='__main__':
 out={}
 for mode in policies:
  a=np.array([run(i,mode) for i in range(12)]);out[mode]=a
  print(mode,a.mean(0),a[:,3].std(ddof=1))
 for x,y in [('signed','mean'),('sparse','union'),('signed','full')]:
  d=out[x][:,3]-out[y][:,3];print(x,y,d.mean(),d.std(ddof=1)/np.sqrt(12),sum(d<0))
