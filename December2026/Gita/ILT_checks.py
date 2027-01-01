"""Exact finite checks for Inverted Looped Transformer, V1. Python 3.10+, no packages.
Run python ILT_checks.py. These checks do not simulate neural learning.
"""
from itertools import combinations,product
from collections import defaultdict
def subsets(items):
    for mask in range(1<<len(items)):
        yield tuple(x for i,x in enumerate(items) if mask>>i&1)
def components(n,edges):
    groups=[{i} for i in range(n)]
    for i,j in edges:
        a=next(g for g in groups if i in g)
        b=next(g for g in groups if j in g)
        if a!=b:
            a.update(b)
            groups.remove(b)
    return groups
def record(x,E,A=()):
    return tuple(x[i]^x[j] for i,j in E)+tuple(x[i] for i in A)
def reset(x,i):
    return x[:i]+(0,)+x[i+1:]
def main():
    count=0
    for n in range(1,5):
        states=list(product(range(2),repeat=n))
        for E in subsets(list(combinations(range(n),2))):
            C=components(n,E)
            for A in subsets(list(range(n))):
                anchored=sum(bool(g.intersection(A)) for g in C)
                assert len({record(x,E,A) for x in states})==2**(n-len(C)+anchored)
                count+=1
            for R in subsets(list(range(n))):
                active=sum(len(g)>1 and bool(g.intersection(R)) for g in C)
                signatures=set()
                for x in states:
                    signatures.add((record(x,E),tuple(record(reset(x,i),E) for i in R)))
                    for i in range(n):
                        y=tuple(b^(j==i) for j,b in enumerate(x))
                        assert record(y,E)==tuple(v^(i in e) for v,e in zip(record(x,E),E))
                assert len(signatures)==2**(n-len(C)+active)
    print(count,'graph/anchor and equally many graph/reset cases passed')
    E=((0,1),(1,2),(0,2))
    for name,encoder in [('parities',lambda x:record(x,E[:2])),('raw AB',lambda x:x[:2]),('parities plus A',lambda x:record(x,E[:2],(0,)))]:
        for label,change in [('unchanged',lambda x:x),('reset A',lambda x:reset(x,0))]:
            hist=defaultdict(lambda:[0,0])
            for x in product(range(2),repeat=3):
                for j,v in enumerate(record(change(x),E)):
                    hist[encoder(x),j][v]+=1
            print(name,label,'optimal mistakes out of 24:',sum(min(v) for v in hist.values()))
if __name__=='__main__':
    main()
