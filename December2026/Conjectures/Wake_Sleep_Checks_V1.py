"""Exact illustrative checks. Python 3.10+, standard library, no training data."""
from fractions import Fraction as F
from itertools import product
from math import comb, prod

def verify(a,b):
    if a!=b: raise ArithmeticError((a,b))
def bern(x,p):return p if x else 1-p
def risk(n,z):
    # Within one wake cell. G is an unobserved long gap; Y is a noisy outcome.
    row=[]
    for g,y in product((0,1),repeat=2):
        eta=F(1+3*g,5)
        row.append((z(g,y,eta),F(1,2)*bern(y,eta)))
    total=F(0)
    for batch in product(row,repeat=n):
        p=F(sum(r[0] for r in batch),n)
        total+=prod(r[1] for r in batch)*(F(1,4)+(p-F(1,2))**2)
    return total
for n in (1,2,4):
    values=[risk(n,z) for z in (lambda g,y,e:y,lambda g,y,e:e,lambda g,y,e:F(1,2))]
    verify(values,[F(1,4)+v/n for v in (F(1,4),F(9,100),F(0))])
    print('n, label, full teacher, rank oracle:',n,*values)
def err(m,p):
    return sum(comb(m,j)*p**j*(1-p)**(m-j)*(F(1,2) if 2*j==m else int(2*j>m)) for j in range(m+1))
def bayes(n,full):
    # likelihood ratio under two possible relevant locations, prior 1/2
    from collections import defaultdict
    tab=defaultdict(lambda:[F(0),F(0)])
    for a,b,y in product((0,1),repeat=3):
        for j in (0,1):
            tab[(a,b,y) if full else (a,y)][j]+=bern(y,F(1+3*(a,b)[j],5))/4
    dist={F(1):F(1)}
    for _ in range(n):
        nxt=defaultdict(F)
        for ratio,p in dist.items():
            for u,v in tab.values():nxt[ratio*u/v]+=p*v
        dist=nxt
    return sum(p*min(1,r) for r,p in dist.items())/2
for n in (1,3,5,9):
    ef=sum(F(comb(n,m),2**n)*err(m,F(1,5)) for m in range(n+1))
    verify(ef,bayes(n,True))
    ec=bayes(n,False)
    expected={1:(305000,305000),3:(267650,290600),5:(247980,267533),9:(226381,250932)}
    verify(tuple(round(10**6*(F(1,5)+F(3,10)*v)) for v in (ef,ec)),expected[n])
    print('Bayes comparison n, replay route error, single route error, replay decision error, single decision error:',n,*[round(float(v),8) for v in (ef,ec,F(1,5)+F(3,10)*ef,F(1,5)+F(3,10)*ec)])
print('Both tables verified.')
