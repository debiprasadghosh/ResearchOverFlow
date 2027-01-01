"""JEBRA032. Python 3.10+, assertions enabled. Exact synthetic comparisons."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
states=list(product((0,1),repeat=2))
tables=list(product((0,1),repeat=4))
fee=F(1,10)
defer=F(3,10)
def kind(t):
    if sum(t) in (0,4):return 'constant'
    if sum(t)!=2:return 'exception'
    return 'parity' if t[0]==t[3] else 'single'
def split(w,i,q):
    return [tuple(p*(q if s[i]==b else 1-q) for p,s in zip(w,states)) for b in (0,1)]
def solve(t,q):
    # Unnormalised weights carry the probability of reaching a node.
    @lru_cache(None)
    def stop(w):
        mass=sum(w)
        yes=sum(x*p for x,p in zip(t,w))
        return min(yes,mass-yes,mass*defer)
    def fixed(w,fields):
        if not fields:return stop(w)
        return fee*sum(w)+sum(fixed(v,fields[1:]) for v in split(w,fields[0],q))
    def tree(w,left,greedy=False):
        costs=[stop(w)]
        for i in left:
            children=split(w,i,q)
            if greedy and fee*sum(w)+sum(map(stop,children))>=stop(w):continue
            costs.append(fee*sum(w)+sum(tree(v,tuple(j for j in left if j!=i),greedy) for v in children))
        return min(costs)
    root=(F(1,4),)*4
    return (stop(root),fixed(root,(0,1)),min(fixed(root,f) for f in [(),(0,),(1,),(0,1)]),
            tree(root,(0,1),True),tree(root,(0,1)))
def brute(t,q):
    # Independent evaluation of nine acquisition trees, using global joint outcomes.
    costs=[]
    for first,mask in [(None,0)]+list(product(range(2),range(4))):
        leaves={}
        for s,y in zip(states,t):
            for obs in states:
                p=F(1,4)
                for b,c in zip(s,obs):p*=q if b==c else 1-q
                path=() if first is None else (obs[first],)
                if path and mask & (1<<path[0]):path+=(obs[1-first],)
                leaves.setdefault(path,[F(0),F(0)])[y]+=p
        costs.append(sum(len(path)*fee*(a+b)+min(a,b,defer*(a+b)) for path,(a,b) in leaves.items()))
    return min(costs)
if __name__=='__main__':
    rows=[solve(t,F(1)) for t in tables]
    means=tuple(sum(col)/16 for col in zip(*rows))
    print('No query, both, best fixed subset, greedy, optimal',means)
    assert means==(F(19,80),F(1,5),F(3,20),F(3,16),F(1,8))
    for k in ['constant','single','parity','exception']:
        group=[r for t,r in zip(tables,rows) if kind(t)==k]
        assert len(set(group))==1
        print(k,len(group),group[0])
    for i in range(50,101):
        q=F(i,100)
        for t in tables:
            cost=solve(t,q)[-1]
            assert cost==brute(t,q)
            if kind(t)=='parity':
                assert cost==min(defer,2*fee+2*q*(1-q))
    for t in tables:
        for j in range(4):
            updated=tuple(x^(i==j) for i,x in enumerate(t))
            assert sum(a!=b for a,b in zip(t,updated))==1
    print('816 comparisons and 64 single-entry changes passed.')
