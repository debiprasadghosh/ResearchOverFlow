from itertools import combinations,product
from collections import Counter
from math import sin,cos,sqrt
def rot(z,n):return z*complex(cos(n*.37),sin(n*.37))
cnt=plans=0;err=0
for n in range(1,10):
 for mask in product([0,1],repeat=n):
  retained=[i for i,v in enumerate(mask) if v]
  if not retained:continue
  cnt+=1
  lag=[n-i-(len(retained)-j) for j,i in enumerate(retained)]
  keys=sorted(set(lag))
  hist=Counter(lag)
  for b in range(1,len(keys)+1):
   plans+=1
   best=max(sum(hist[i] for i in opts) for opts in combinations(keys,b))
   top=[k for k,_ in hist.most_common(b)]
   assert best==sum(hist[i] for i in top)
   for j,i in enumerate(retained):
    q=complex(.9,-.2);k=complex(.4+.01*j,.3)
    qshift=lag[j] if lag[j] in top else top[0]
    old=rot(k,j-len(retained))
    reused=rot(old,qshift-lag[j])
    err=max(err,abs((rot(q,qshift).conjugate()*reused).real-(q.conjugate()*rot(k,i-n)).real))
assert err<1e-12
print(cnt,plans,err)
