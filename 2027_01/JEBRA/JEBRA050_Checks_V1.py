"""JEBRA050. Python 3.10+, standard library only. CSV to stdout.
Exhaustive subset scoring and exact partition optimization in integer units."""
from math import comb,lcm
from fractions import Fraction as F
from functools import cache
import csv,sys
def channel(b,f):
    return f*(b+12*(1-b))/13,f*(b-F(4,7))-F(1,20)
A=channel(F(9,10),F(1,2));B=channel(F(3,5),F(31,68))
P=[F(1,10),F(1,4),F(1,2),F(3,4)]
N=range(11);ALL=2047
def signed(p,n,k):
    def term(s,g):return comb(n,k)*s**k*(1-s)**(n-k)*g
    return p*term(*A)+(1-p)*term(*B)
S=[tuple(signed(p,n,k) if k<=n else F(0) for p in P for k in N) for n in N]
D=lcm(*(x.denominator for row in S for x in row))
S=[tuple(int(x*D) for x in row) for row in S]
assert all(S[n][11*i+k]!=0 for n in N for i in range(4) for k in range(n+1))
def cutoff(i,n):return sum(S[n][i*11+k]>0 for k in range(n+1))-1
def differ(n,m,t):
    return any(S[n][i*11+k]*S[m][i*11+k]<0 for i in range(t) for k in range(min(n,m)+1))
def certificate(t):
    starts=[0]+list(range(10-t,10))
    groups=[list(range(a,b)) for a,b in zip(starts,starts[1:]+[11])]
    assert all(not differ(n,m,t) for g in groups for n in g for m in g)
    reps=[5]+starts[1:]
    assert all(differ(n,m,t) for n in reps for m in reps if n!=m)
    return groups
def members(mask):return [n for n in N if mask>>n&1]
def mask(g):return sum(1<<n for n in g)
W=[0]*2048
for x in range(1,2048):
    W[x]=sum(max(0,sum(c)) for c in zip(*(S[n] for n in members(x))))
@cache
def best(x,m):
    if m==1:return W[x],(x,)
    low=x&-x;rest=x^low;z=rest;ans=(-1,())
    while True:
        y=rest^z
        if y.bit_count()>=m-1:
            v,groups=best(y,m-1)
            ans=max(ans,(W[low|z]+v,(low|z,)+groups))
        if z==0:break
        z=(z-1)&rest
    return ans
def rows():
    for t in range(1,5):certificate(t)
    full=sum(W[1<<n] for n in N)
    assert full==best(ALL,5)[0]>best(ALL,4)[0]
    assert best(ALL,2)[0]==max(W[x]+W[ALL^x] for x in range(1,ALL) if x&1)
    for n in N:yield ['cutoff',n,*[cutoff(i,n) for i in range(4)],'','','','','','']
    designs=[('optimal',best(ALL,m)[1]) for m in range(1,6)]
    designs.extend([('any_survives',(1,2046)),('all_survive',(1023,1024)),
        ('certificate',tuple(map(mask,certificate(4)))),('count',tuple(1<<n for n in N))])
    for label,parts in designs:
        val=sum(W[g] for g in parts)
        scale=F(1000,44*D)
        yield [label,'','','','','',len(parts),(len(parts)-1).bit_length(),
            '|'.join(' '.join(map(str,members(g))) for g in parts),
            float(scale*val),float(scale*(val-W[ALL])),float(scale*(full-val))]
if __name__=='__main__':
    w=csv.writer(sys.stdout)
    w.writerow('design n p10 p25 p50 p75 symbols bits groups score_vs_skip_per_1000 gain_vs_no_status_per_1000 regret_per_1000'.split())
    w.writerows(rows())
