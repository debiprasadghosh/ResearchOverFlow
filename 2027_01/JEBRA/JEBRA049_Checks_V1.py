"""JEBRA049. Python 3.10+, standard library only. CSV to stdout.
All probabilities rational until export. Source parameters from JEBRA048."""
from fractions import Fraction as F
from math import comb
from itertools import product
import csv,sys
N=10
def source(b,f):
    s=f*((1-b)*F(12,13)+b*F(1,13))
    return s,f*(b-F(4,7))-F(1,20)
A=source(F(9,10),F(1,2))
B=source(F(3,5),F(31,68))
T=-B[1]/(A[1]-B[1])
assert T==F(11,45)
def binom(n,k,p):
    return comb(n,k)*p**k*(1-p)**(n-k)
def pmf(mode,r,s):
    if mode=='independent':return [binom(N,k,r*s) for k in range(N+1)]
    good=[r*binom(N,k,s) for k in range(N+1)]
    if mode=='flagged':return good+[1-r]
    assert mode=='shared'
    good[0]+=1-r
    return good
def brute(s,r):
    # Enumerate true audit strings, then thin the actual mismatch count.
    out=[F(0)]*(N+1)
    for z in product((0,1),repeat=N):
        m=sum(z)
        w=s**m*(1-s)**(N-m)
        for k in range(m+1):out[k]+=w*binom(m,k,r)
    return out
def run(p,r,mode):
    x,y=[pmf(mode,r,s) for s,g in (A,B)]
    assert sum(x)==sum(y)==1
    assert sum(k*x[k] for k in range(N+1))==N*r*A[0]
    assert sum(k*y[k] for k in range(N+1))==N*r*B[0]
    base=max(0,p*A[1]+(1-p)*B[1])
    best=naive=ignore=F(0);buy=[]
    for k,(xa,xb) in enumerate(zip(x,y)):
        if not xa+xb:continue
        score=p*xa*A[1]+(1-p)*xb*B[1]
        if score>0:best+=score;buy.append(str(k) if k<=N else 'outage')
        if k>N:
            naive+=base*(1-r);ignore+=base*(1-r)
            continue
        if p*binom(N,k,A[0])*A[1]+(1-p)*binom(N,k,B[0])*B[1]>0:naive+=score
        if p*A[0]**k*A[1]+(1-p)*B[0]**k*B[1]>0:ignore+=score
    assert best>=base and best>=naive and best>=ignore
    mass=p*x[0]+(1-p)*y[0]
    post=p*x[0]/mass if mass else None
    return [p,r,mode,N*r*(p*A[0]+(1-p)*B[0]),mass,post,' '.join(buy) or 'none',
            1000*(best-base),1000*(naive-base),1000*(ignore-base)]
def results():
    for s,g in (A,B):
        for r in (F(1,2),F(9,10),F(1)):
            assert pmf('independent',r,s)==brute(s,r)
    for p in [F(1,10),F(1,4)]:
        full=run(p,F(1),'independent')[7]
        for i in range(101):
            r=F(i,100)
            ind,shared,flagged=[run(p,r,m) for m in ('independent','shared','flagged')]
            assert flagged[7]==r*full and shared[7]<=flagged[7] and ind[7]<=full
            yield from (ind,shared,flagged)
def limits():
    p=F(1,10)
    for mode in ('independent','shared'):
        lo,hi=F(0),F(1)
        for _ in range(48):
            mid=(lo+hi)/2
            if run(p,mid,mode)[7]>0:hi=mid
            else:lo=mid
        print(mode,float(hi),file=sys.stderr)
    r=F(9,10)
    for alpha in (F(0),F(1,10)):
        h=p*A[1]*(1-A[0])**N+(1-p)*B[1]*(1-B[0])**N
        loss=-(p*A[1]+(1-p)*B[1])
        eta=1-r*(1-alpha)*h/((1-r)*loss)
        assert r*(1-alpha)*h==(1-r)*(1-eta)*loss
        print('false alarm',float(alpha),'sensitivity threshold',float(eta),file=sys.stderr)

if __name__=='__main__':
    limits()
    w=csv.writer(sys.stdout)
    w.writerow('prior_A survival mode expected_marks empty_probability posterior_A_given_empty buy_counts optimal_gain_per_1000 perfect_log_gain_per_1000 ignore_blanks_gain_per_1000'.split())
    for row in results():w.writerow([float(x) if isinstance(x,F) else x for x in row])
