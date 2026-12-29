"""Exact arithmetic for the constructed examples in Planning and Memory XXI–XXV.
Run with Python 3.9 or later, without optimisation. No third-party imports.
"""
from fractions import Fraction as F
from itertools import combinations, product

def rule(g, x, v):
    return g*x*v

assert all(rule(-1,x,1) != rule(1,x,1) for x in [-1,1])
assert all(rule(g,x,0)==0 for g,x in product([-1,1], repeat=2))
assert next(n for n in range(1,10) if 2*n>6+F(1,2)*n)==5
print("XXI: distinct policies, hold, and break-even checked")

def solve(j,m):
    z=[F(a,b) for a,b in zip(j,m)]
    scale=sum(a*b for a,b in zip(z,j))
    return tuple(a/scale for a in z)

def effort(x,m):
    return sum(a*a*b for a,b in zip(x,m))/2

u=solve([1,2],[1,1])
w=solve([1,2],[1,4])
z=solve([1,1],[1,F(1,4)])
assert u==(z[0],z[1]/2)==(F(1,5),F(2,5))
assert w==(F(1,2),F(1,4))
assert effort(w,[1,4])==F(1,4)
assert effort(w,[1,1])/effort(u,[1,1])==F(25,16)
print("XXII: minimum effort and coordinate change checked")

cost=dict(zip(product([0,1],repeat=2),[4,0,3,1]))
assert [min(s,key=cost.get) for s in [cost,[(0,0),(1,1)],[(0,0)]]]==[(0,1),(1,1),(0,0)]
print("XXIII: independent, coupled, and revised solutions checked")

for hazard,optimal,limited in [(F(1,50),5,3),(F(1,10),2,1)]:
    # Enumerate the first invalidation at gap j, costing k-j stale trials.
    def loss(k):
        stale=sum((1-hazard)**(j-1)*hazard*(k-j) for j in range(1,k))
        return F(1,10)+(1+4*stale)/k
    choices=range(1,51)
    assert min(choices,key=loss)==optimal
    assert min((k for k in choices if 1-(1-hazard)**(k-1)<=F(1,20)),key=loss)==limited
    print("XXIV:",hazard,optimal,limited,[round(float(loss(k)),4) for k in [1,2,5,8]])

def gain(pair,v,checked=True):
    def value(R,valid):
        ab=8 if valid else (0 if checked else -12)
        return ab*({'A','B'}<=R)+5*len(R & {'C','D'})
    result=0
    for mask in product([0,1],repeat=4):
        R={a for a,b in zip("ABCD",mask) if b}
        for valid,p in [(True,v),(False,1-v)]:
            result+=p*(value(R|set(pair),valid)-value(R,valid))/16
    return result

for i in range(61):
    v=F(i,60)
    gains={''.join(s):gain(s,v) for s in combinations('ABCD',2)}
    assert gains['AB']==6*v and gains['CD']==5 and gains['AC']==2*v+F(5,2)
    assert max(gains.values())==max(5,6*v)
    assert gain('AB',v,False)==15*v-9
assert gain('AB',F(5,6))==5
assert gain('AB',F(1,2),False)==-F(3,2)
print("XXV: all six pairs across 61 validity levels checked")
