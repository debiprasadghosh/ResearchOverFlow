"""Run with Python 3 and NumPy. Columns: scale, (block size, corrections), [mean relative error, mean cosine], minimum cosine. Serial simulation only."""
import numpy as np
n=64;m=4
for scale in [.1,.35]:
 res={}
 for seed in range(32):
  rng=np.random.default_rng(seed)
  W=rng.normal(size=(n,m,m))*scale/2;b=rng.normal(size=(n,m))*.1;u=rng.normal(size=m);t=rng.normal(size=m)
  x=[];v=[]
  for i in range(n):
   x.append(sum(v[i-(i&-i):i]) if i else u)
   v.append(np.tanh(W[i]@x[-1]+b[i]))
  v=np.array(v);x=np.array(x);g=v.sum(0)-t;J=(1-v*v)[:,:,None]*W
  def local(B,h):
   a=h.repeat(B,axis=0)
   for i in range(n-1,0,-1):
    if i%B:a[i-(i&-i):i]+=J[i].T@a[i]
   e=(1-v*v)*a
   return np.concatenate([e.flatten(),(e[:,:,None]*x[:,None,:]).flatten()]),np.einsum('ijk,ij->ik',J[::B],a[::B])
  G=local(n,g[None])[0]
  for B in [1,4,8,16]:
   K=n//B;h=np.tile(g,(K,1))
   for r in range(K):
    D,c=local(B,h)
    if r in [0,1,2]:
     res.setdefault((B,r),[]).append([np.linalg.norm(G-D)/np.linalg.norm(G),G@D/(np.linalg.norm(G)*np.linalg.norm(D))])
    if r==K-1:assert np.allclose(D,G);break
    h=np.tile(g,(K,1))
    for j in reversed(range(1,K)):h[j-(j&-j):j]+=c[j]
 for k,a in res.items():print(scale,k,np.round(np.mean(a,0),5),round(min(np.array(a)[:,1]),5))
