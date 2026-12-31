"""Exact audit of the two-query tree, Python 3 standard library.
State (a,p) uses None for a hidden fact. A change requires verified A=1.
"""
from fractions import Fraction as F
from itertools import product
def trees(alpha,p,ca,cp,a=None,b=None):
    yield ('keep',F(0))
    if a==1:
        yield ('change',2*(p if b is None else b)-1)
    for k,prob,c in [('A',alpha,ca),('P',p,cp)]:
        if (a if k=='A' else b) is not None:continue
        branches=[list(trees(alpha,p,ca,cp,*((v,b) if k=='A' else (a,v)))) for v in (0,1)]
        for (n0,v0),(n1,v1) in product(*branches):
            yield (f'{k}({n0},{n1})', (1-prob)*v0+prob*v1-c)
def audit(alpha,p,ca,cp):
    t=list(trees(alpha,p,ca,cp))
    val=lambda k:max(x for n,x in t if n.startswith(k))
    A=alpha*max(0,2*p-1,p-cp)-ca
    P=p*max(0,alpha-ca)-cp
    assert val('A')==A and val('P')==P
    assert max(x for n,x in t)==max(0,A,P)
    if cp<=min(p,1-p) and ca<=alpha:
        assert A-P==cp*(1-alpha)-ca*(1-p)
    return len(t),A,P,max(0,A,P)
if __name__=='__main__':
    for z in [10,12,F(25,2),13,20]:
        n,a,b,v=audit(F(1,2),F(3,5),F(z)/100,F(1,10))
        print('authority cost',float(F(z)/100),'A first, P first, best:',float(a),float(b),float(v))
    count=0
    for i,j,k,l in product(range(1,10), range(1,10), range(0,11),range(0,11)):
        audit(F(i,10),F(j,10),F(k,10),F(l,10))
        count+=1
    print(n,'deterministic trees per setting;',count,'grid settings passed.')
