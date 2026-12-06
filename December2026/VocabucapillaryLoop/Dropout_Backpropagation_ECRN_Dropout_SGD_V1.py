"""Serial NumPy simulation of backward junction masks, Python 3."""
import numpy as np
from itertools import combinations
N=16
def run(seed,mode,lr=.025):
 r=np.random.default_rng(seed);m=np.random.default_rng(100+seed)
 X=r.normal(size=(640,4));Y=np.tanh(X@r.normal(size=(4,4))*.6)
 W=r.normal(size=(N,4,4))*.1
 def forward(x):
  a=[];v=[]
  for j in range(N):
   a.append(sum(v[j-(j&-j):j]) if j else x)
   v.append(np.tanh(a[j]@W[j]))
  return np.array(a),np.array(v)
 for t in range(200):
  idx=r.integers(512,size=32);a,v=forward(X[idx]);g=(v.sum(0)-Y[idx])/32
  keep=(0,1) if mode=='fixed' else tuple(m.choice(4,2,replace=False))
  if mode=='full' or mode=='switch' and t>=120:keep=range(4)
  z=np.tile(g,(N,1,1));D=np.empty_like(W)
  for j in reversed(range(N)):
   h=z[j]*(1-v[j]**2);D[j]=a[j].T@h
   if j and (j&-j).bit_length()-1 in keep:z[j-(j&-j):j]+=h@W[j].T
  W-=lr*D
  if t in (119,199):
   yield .5*np.sum((forward(X[512:])[1].sum(0)-Y[512:])**2)/128
results={}
for mode in ['full','fixed','random','switch']:
 a=np.array([list(run(i,mode)) for i in range(12)])
 results[mode]=a[:,1]
 print(mode,a.mean(0),a.std(0,ddof=1))
for mode in ['full','fixed','random']:
 diff=results['switch']-results[mode]
 print(mode, diff.mean(),diff.std(ddof=1)/np.sqrt(12),sum(diff<0))
for lr in [.0125,.05]:
 for mode in ['full','random','switch']:
  a=np.array([list(run(i,mode,lr)) for i in range(12)])
  print(lr,mode,a[:,1].mean(),np.isfinite(a).all())
