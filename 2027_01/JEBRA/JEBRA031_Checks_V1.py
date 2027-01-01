"""JEBRA031. Python 3.10+, assertions enabled. All costs are synthetic."""
from fractions import Fraction as F
from itertools import product

def static(n,m=8):
    return min(4*n,12+n,8+2*m)

def dp(dist,m=8):
    """At each request compare lookup, permanent split and full replacement."""
    assert sum(dist.values())==1 and min(dist)>0
    v=F(0)
    trace={}
    for t in range(max(dist),0,-1):
        mass=sum(p for n,p in dist.items() if n>=t)
        mean=sum((n-t+1)*p for n,p in dist.items() if n>=t)/mass
        survive=(mass-dist.get(t,0))/mass
        costs={'lookup':4+survive*v,'split':12+mean,'rewrite':8+2*m}
        v=min(costs.values())
        trace[t]=(v,tuple(a for a,c in costs.items() if c==v))
    return trace

def enumerate_policies(dist,m):
    # Try every possible number of initial lookups and both permanent actions.
    return min(sum(p*(4*min(n,k)+(0 if n<=k else
                     (12+n-k if split else 8+2*m))) for n,p in dist.items())
               for k in range(max(dist)+1) for split in (False,True))

if __name__=='__main__':
    count=0
    for k,m in product(range(1,10),range(17)):
        dist={k:F(1,2),20-k:F(1,2)}
        wait=4*k+F(static(20-2*k,m),2)
        optimum,first=dp(dist,m)[1]
        assert optimum==min(22,8+2*m,wait)==enumerate_policies(dist,m)
        assert sum(p*static(n,m) for n,p in dist.items())<=optimum<=static(10,m)
        count+=1
        if m==8:print('short',k,'long',20-k,'wait',wait,'optimum',optimum,first)
    for n,m in product(range(1,41),range(17)):
        assert dp({n:F(1)},m)[1][0]==static(n,m)
    mix={1:F(1,2),19:F(1,2)}
    assert dp(mix)[1]==(16,('lookup',)) and dp(mix)[2]==(24,('rewrite',))
    assert sum(p*static(n) for n,p in mix.items())==14
    for m in [2,7,8,11,15]:
        print('groups',m,'fixed',static(10,m),'adaptive',dp(mix,m)[1],dp(mix,m)[2])
    print(count,'two-horizon settings and 680 known horizons passed.')
    # Section 5.2. The adapter is another permanent action.
    plans={(k,name):sum(p*(4*min(n,k)+(setup+rate*(n-k) if n>k else 0))
                         for n,p in mix.items())
           for k in range(20)
           for name,setup,rate in [('adapter',6,1),('rewrite',24,0),('split',12,1)]}
    assert min(plans.values())==16
    assert {key for key,v in plans.items() if v==16}=={(0,'adapter'),(1,'adapter'),(1,'rewrite')}
    print('Adapter tie verified.')
