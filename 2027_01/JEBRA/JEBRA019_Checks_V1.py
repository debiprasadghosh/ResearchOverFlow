"""Exact finite audit for JEBRA019. Python 3.10+, standard library, assertions on."""
from itertools import product
from collections import Counter, defaultdict
from fractions import Fraction as F

def shift(x,r):
    return x[r:]+x[:r]

def changes(x):
    return sum(a!=b for a,b in zip(x,shift(x,1)))

def energy(x,b):
    # Sum of squared, orthonormal Haar coefficients at support b.
    return F(sum((sum(x[i:i+b//2])-sum(x[i+b//2:i+b]))**2
                 for i in range(0,len(x),b)),b)

def P(x,b):
    return tuple(F(sum(x[i:i+b]),b) for i in range(0,len(x),b) for _ in range(b))

def minus(x,y):
    return tuple(a-b for a,b in zip(x,y))

def dot(x,y):
    return sum(a*b for a,b in zip(x,y))

def profile(x):
    return tuple(energy(x,b) for b in (2,4,8))

def avg(x):
    return tuple(sum(col)/8 for col in zip(*(profile(shift(x,r)) for r in range(8))))

def longest(x):
    return max(k for k in range(1,5) if any(shift(x,i)[:k]==(1,)*k for i in range(8)))

def main():
    patterns=[x for x in product((-1,1),repeat=8) if sum(x)==0]
    assert len(patterns)==70
    groups=[defaultdict(Counter) for _ in range(6)]
    sensitivity=Counter()
    for x in patterns:
        bands=[minus(P(x,b//2),P(x,b)) for b in (2,4,8)]
        assert tuple(map(sum,zip(*bands)))==x
        assert tuple(dot(v,v) for v in bands)==profile(x)
        assert all(dot(v,w)==0 for i,v in enumerate(bands) for w in bands[:i])
        assert sum(profile(x))==8
        t=changes(x)
        assert energy(x,2)+energy(shift(x,1),2)==2*t
        assert avg(x)[0]==t
        sensitivity['profile']+=profile(x)!=profile(shift(x,1))
        sensitivity['fine']+=energy(x,2)!=energy(shift(x,1),2)
        sensitivity['winner']+=profile(x).index(max(profile(x)))!=profile(shift(x,1)).index(max(profile(shift(x,1))))
        for g,key in zip(groups, [dot(x,x),profile(x)[0],profile(x),avg(x)[0],avg(x),t]):
            g[key][t]+=1
    def optimal(feature):
        tab=defaultdict(Counter)
        for v in patterns:
            tab[feature(v)][longest(v)]+=1
        return sum(max(q.values()) for q in tab.values())
    print('positive run correct', [optimal(f) for f in (lambda x:8,profile,changes,avg,lambda v:(avg(v),longest(v)>=3))])
    v=(1,1,1,-1,-1,1,-1,-1)
    neg=tuple(-a for a in v)
    assert avg(v)==avg(neg)==(4,3,1) and (longest(v),longest(neg))==(3,2)
    tab5=defaultdict(Counter)
    for x in patterns:
        tab5[avg(x)][longest(x)]+=1
    print("Table 5: averaged energies, positive run lengths and counts")
    for k,row in sorted(tab5.items()):
        print(tuple(map(str,k)),dict(row))
    assert len(tab5)==7 and [v for v in tab5.values() if len(v)>1]==[Counter({2:8,3:8})]
    assert [optimal(f) for f in (lambda x:8,profile,changes,avg,lambda v:(avg(v),longest(v)>=3))]==[36,42,58,62,70]
    assert [sum(max(row.values()) for row in g.values()) for g in groups]==[36,48,48,70,70,70]
    assert (sensitivity['profile'],sensitivity['fine'],sensitivity['winner'])==(52,36,12)
    print('classes',Counter(map(changes,patterns)))
    print('changed on shift by one; ties favour fine',sensitivity)
    for name,g in zip(('total','fine','profile','two phases fine mean','averaged profile','transition count'),groups):
        print(name,'keys',len(g),'correct',sum(max(row.values()) for row in g.values()))
    for k,v in sorted(groups[2].items()):
        print(tuple(map(int,k)),[v[t] for t in (2,4,6,8)])
    step=(1,1,1,1,-1,-1,-1,-1)
    alt=(1,-1)*4
    assert P(step,4)==step and P(step,8)==(0,)*8
    assert sum(profile(alt))==8 and sum(profile(minus(alt,alt)))==0
    for r in range(4):
        print('step phase',r,tuple(map(int,profile(shift(step,r)))))
    print('phase means',avg(step),avg(alt))
    # Non-circular, unpaired boundary samples omitted.
    for x in product((-1,1),repeat=8):
        assert (energy(x,2)+energy(x[1:-1],2))/2==changes(x)-(x[0]!=x[-1])
    print('All assertions passed.')
if __name__=='__main__': main()
