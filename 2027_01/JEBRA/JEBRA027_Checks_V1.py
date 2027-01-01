"""JEBRA027. Exact risk and schedule checks. Python 3.10+, standard library."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from functools import lru_cache
COSTS=[F(1,100),F(1,25),F(1,10),F(1,4)]
SETUP=[F(i,100) for i in range(51)]
LEVELS=[F(i,10) for i in range(11)]
LIMIT=12
def V(n,r):return r+(1-r)/n
@lru_cache(None)
def risk(n,m,r):
    p=1/V(n,r)
    return 1/(p+(1/V(m,r) if m else 0))
def options(r,c,f):
    def loss(n,m):return risk(n,m,r)+c*(n+m-1)+f*(m>0)
    plans=[(n,k-n) for k in range(1,LIMIT+1) for n in range(k,0,-1)]
    def best(L):return min(L,key=lambda nm:loss(*nm))
    global_best=best(plans)
    single=best([nm for nm in plans if not nm[1]])
    assert single[0]==next((n for n in range(1,LIMIT) if (1-r)<=c*n*(n+1)),LIMIT)
    balanced=[(k,0) for k in range(1,LIMIT+1)]+[((k+1)//2,k//2) for k in range(2,LIMIT+1)]
    assert loss(*best(balanced))==loss(*global_best)
    n,m=1,0
    while n+m<LIMIT:
        pick=best([(n,m),(n+1,m),(n,m+1)])
        if pick==(n,m):break
        n,m=pick
    return global_best,single,(n,m),loss
def main():
    count=Counter(); worst=F(0);sample=None
    for r,c,f in product(LEVELS,COSTS,SETUP):
        opt,single,g,loss=options(r,c,f)
        naive=options(F(0),c,f)[1]
        count['cases']+=1
        count['second essential']+=loss(*single)>loss(*opt)
        for k,p in [('greedy',g),('one',single),('naive',naive)]:
            gap=loss(*p)-loss(*opt)
            assert gap>=0
            count[k+' worse']+=gap>0
            count[k+' regret']+=gap
        gap=loss(*g)-loss(*opt)
        if gap>worst:
            worst=gap;sample=(r,c,f,opt,loss(*opt),g,loss(*g))
    print(count);print('max greedy regret',worst,sample)
    for k in ['greedy','one','naive']:print(k,float(count[k+' regret']/count['cases']))
    for r in LEVELS:
        for n in range(1,13):
            assert V(n,r)==(n+n*(n-1)*r)/(n*n)
            assert V(n,r)-V(n+1,r)==(1-r)/(n*(n+1))
            if r==1:assert V(n,r)==1
            for m in range(1,13-n):
                a,b=V(n,r),V(m,r)
                assert risk(n,m,r)==(a*b*b+b*a*a)/(a+b)**2
    for r in LEVELS:
        print('rho',r,'n*',options(r,F(1,25),0)[1][0])
    assert [count[k] for k in ('cases','one worse','naive worse','greedy worse')]==[2244,1004,1572,1]
    assert worst==F(1,1650)
    assert V(4,F(1,4))==F(7,16) and risk(3,3,F(1,4))==F(1,4)
    assert risk(2,1,F(3,10))==F(13,33)
    assert F(11,15)-F(13,33)-F(1,5)==F(23,165)
    for fee in [F(23,165),F(7,50),F(29,200),F(3,20)]:
        o,s,g,l=options(F(3,10),F(1,10),fee)
        assert (l(*g)>l(*o))==(F(23,165)<fee<F(3,20))
    assert sum(options(r,c,f)[3](*options(r,c,f)[2])>options(r,c,f)[3](*options(r,c,f)[0])
               for r,c,f in product(LEVELS,COSTS,SETUP[::10]))==0
    print('All checks passed.')
if __name__=='__main__':main()
