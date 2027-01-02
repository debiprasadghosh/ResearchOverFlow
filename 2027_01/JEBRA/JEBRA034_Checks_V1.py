"""JEBRA034. Python 3.10+ with assertions enabled, standard library only."""
from itertools import product
from collections import Counter
bits=(0,1)
pairs=list(product(bits,repeat=2))
menus=[frozenset(t for j,t in enumerate(pairs) if mask>>j&1) for mask in range(1,16)]
def project(x,e):return tuple(x[i] for i in e)
def feasible(x,edges,rs):
    return all(project(x,e) in r for e,r in zip(edges,rs))
def prune(edges,rs,n,pin=None):
    dom=[set(bits) for _ in range(n)]
    if pin is not None:dom[0]={pin}
    while True:
        old=list(map(set,dom))
        for (i,j),r in zip(edges,rs):
            good=[(a,b) for a,b in r if a in dom[i] and b in dom[j]]
            dom[i]&={a for a,b in good}
            dom[j]&={b for a,b in good}
        if not all(dom):return None
        if old==dom:return dom
def construct(edges,rs,dom):
    # Greedy traversal after support pruning. On a ring the first bit is fixed.
    x=[min(d) for d in dom]
    for (i,j),r in zip(edges,rs):
        if j!=0:x[j]=min(b for b in dom[j] if (x[i],b) in r)
    assert feasible(x,edges,rs)
    return tuple(x)
def run(ring):
    n=3 if ring else 4
    edges=[(0,1),(1,2),(2,0 if ring else 3)]
    counts=Counter()
    for rs in product(menus,repeat=3):
        counts['cases']+=1
        solutions=[x for x in product(bits,repeat=n) if feasible(x,edges,rs)]
        pair_ok=all(any(feasible(x,[edges[i],edges[j]],[rs[i],rs[j]]) for x in product(bits,repeat=n))
                    for i,j in [(0,1),(1,2),(0,2)])
        dom=prune(edges,rs,n)
        assert not solutions or (pair_ok and dom)
        counts['feasible']+=bool(solutions)
        counts['pair_false']+=bool(pair_ok and not solutions)
        counts['prune_false']+=bool(dom and not solutions)
        if dom:
            independent=tuple(min(s) for s in dom)
            counts['min_failed_despite_solution']+=bool(solutions and not feasible(independent,edges,rs))
        found=[]
        for pin in (bits if ring else (None,)):
            d=prune(edges,rs,n,pin)
            if d:found.append(construct(edges,rs,d))
        assert bool(found)==bool(solutions)
        assert all(x in solutions for x in found)
    return counts
if __name__=='__main__':
    for ring in [False,True]:
        result=run(ring)
        print('ring' if ring else 'chain',result)
        assert result['cases']==3375 and result['prune_false']==4*int(ring)
    print('All 6750 comparisons passed.')
