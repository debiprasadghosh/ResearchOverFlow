"""JEBRA048. Standard-library Python 3.10+. Run to stdout for the CSV.
All value, threshold and enumeration checks use rational arithmetic.
"""
from fractions import Fraction as F
from math import comb
from itertools import product
from functools import cache
import csv,sys
q,a,c=F(4,7),F(12,13),F(1,20)
def channel(b,f):
    def mismatch(t):return f*(t*(1-b)+(1-t)*b)
    return mismatch(q),mismatch(a),f*(b-q)-c
A=channel(F(9,10),F(1,2))
B=channel(F(3,5),F(31,68))
assert A[0]==B[0]==F(31,140) and A[2]>0>B[2]
def likelihood(w,n,k):
    return w[1]**k*(1-w[1])**(n-k)
def score(p,n,k):
    return p*likelihood(A,n,k)*A[2]+(1-p)*likelihood(B,n,k)*B[2]
@cache
def V(p,n):
    return sum(comb(n,k)*max(F(0),score(p,n,k)) for k in range(n+1))
def gain(p,n):return V(p,n)-V(p,0)
def brute(p):
    # Direct sequence enumeration and compression into two local bits.
    groups={}
    total=F(0)
    for seq in product((0,1),repeat=10):
        x=score(p,10,sum(seq))
        total+=max(0,x)
        key=(any(seq[:5]),any(seq[5:]))
        groups[key]=groups.get(key,0)+x
    assert total==V(p,10)
    return sum(max(0,x) for x in groups.values())-V(p,0)
def rows():
 for p in [F(1,10),F(1,4)]:
    local=brute(p)
    if p==F(1,10):
        assert all(gain(p,n)==0 for n in range(9)) and gain(p,9)>0
        assert local==gain(p,10)
    else:assert local<gain(p,10)
    for n in range(51):
        assert V(p,n+1)>=V(p,n) and V(p,n)<=p*A[2]
        buy=[k for k in range(n+1) if score(p,n,k)>0]
        assert buy==list(range(len(buy)))
        yield ['audits',p,n,len(buy)-1,V(p,n),gain(p,n),local if n==10 else None,
               None,None,None,None,None,None,None]
    lone=gain(p,5);paired=gain(p,10)-lone
    states={(i,j):gain(p,5*(i+j)) for i,j in product((0,1),repeat=2)}
    baseline=sum(states.values())/4
    for h in [F(1,5),F(1,2),F(4,5)]:
        prob={st:F(1,4) for st in states}
        for j,frac in enumerate([1-h,h]):
            prob[0,j]-=frac/5
            prob[1,j]+=frac/5
        assert min(prob.values())>=0 and sum(prob.values())==1
        assert prob[1,0]+prob[1,1]==F(7,10) and prob[0,1]+prob[1,1]==F(1,2)
        lift=sum(prob[st]*states[st] for st in states)-baseline
        assert lift==((1-h)*lone+h*paired)/5
        for H in (100,1000,10000):
            fee=F(2,25)
            yield ['rescue',p,10,None,None,None,None,h,H,lone,paired,H*lift,fee,H*lift-fee]
if __name__=='__main__':
 out=csv.writer(sys.stdout)
 out.writerow('kind prior_A n max_buy_mismatches V_per_conflict gain_per_conflict two_local_bits_gain partner_given_rescue horizon lone_slope paired_slope gross_rescue rehearsal_fee net_rescue'.split())
 for row in rows():out.writerow([float(x) if isinstance(x,F) else x for x in row])
