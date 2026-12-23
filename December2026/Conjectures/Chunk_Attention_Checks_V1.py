"""Exact finite checks for the Bounded Chunk Attention Conjecture. Python 3.10+."""
from itertools import product,combinations
from math import comb
def check(x):
    if not x: raise ArithmeticError('failed')
def cost(m,r,a,b=1):
    q,s=divmod(m,r)
    return r*a + b*((r-s)*q*q+s*(q+1)**2)
def plan(m,k,a,b=1):
    return min((cost(m,r,a,b),r) for r in range((m+k-1)//k,m+1))
cases=0
for m in range(1,13):
    sums={}
    for marks in product([0,1],repeat=m-1):
        cuts=[0]+[j+1 for j,x in enumerate(marks) if x]+[m]
        parts=[y-x for x,y in zip(cuts,cuts[1:])]
        r=len(parts)
        sums[r]=min(sums.get(r,m*m+1),sum(x*x for x in parts))
        cases+=1
    for r,v in sums.items():check(v==cost(m,r,0))
print('Ordered partitions:',cases)
for a in [4,25,100]:
    out=[plan(20,k,a) for k in range(1,21)]
    check(all(x[0]>=y[0] for x,y in zip(out,out[1:])))
    print('setup',a,'best cost, passes',out[-1],'smallest cap reaching minimum',out.index(out[-1])+1)
for k in (1,2,3,4,5,6,7,8,10,12,16,20):
    r=(20+k-1)//k
    print('cap, optimized, fewest passes balanced, padded:',k,plan(20,k,25),cost(20,r,25),r*(25+k*k))
# Width of the union of selected identifiers, compared with the mean per head.
hist={}
choices=list(combinations(range(6),2))
for heads in product(choices,repeat=3):
    w=len(set().union(*heads))
    hist[w]=hist.get(w,0)+1
check(sum(hist.values())==comb(6,2)**3 and min(hist)==2 and max(hist)==6)
print('Three heads selecting two of six each:',hist)
print('All checks passed.')
