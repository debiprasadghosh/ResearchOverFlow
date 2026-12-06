"""Exact formal-word enumeration for the 16-leaf binary ECRN. Python 3."""
from collections import Counter
from math import log,exp
def words(seq):
 if len(seq)==1:return Counter({tuple(seq):1})
 m=len(seq)//2
 a,b=words(seq[:m]),words(seq[m:])
 out=a.copy()
 for x,n in a.items():
  for y,k in b.items(): out[x+y]+=n*k
 return out
for k in [1,2,4,8,16]:
 x=words([i%k for i in range(16)])
 assert sum(x.values())==1806
 print(k,len(x),max(x.values()),round(exp(-sum(n/1806*log(n/1806) for n in x.values())),2))
for s in [list(range(8))+list(range(4))*2,list(range(4))*3+list(range(4,8)),list(range(4))+list(range(4,8))*2+list(range(8,12))]:
 x=words(s);print(s,len(x),max(x.values()))
for j in range(16):
 s=[i%4 for i in range(16)];s[j]=4
 print(j,len(words(s)))
def labels(k,L):
 return [i%k if i%k or i==0 or (i//k)%2 else k+(i//k & -(i//k)).bit_length()-2 for i in range(k*L)]
for k in [1,2,4,8,16]:
 s=labels(k,16//k);print(s,len(set(s)));assert len(words(s))==1806
