"""JEBRA018. Python 3.10+, standard library, assertions enabled."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def scale(x,s): return tuple(t*s for t in x)
basis=((1,1,1,1),(1,1,-1,-1),(1,-1,0,0),(0,0,1,-1))
Z=(0,0,0,0)
def parts(x): return [scale(b,F(dot(x,b),dot(b,b))) for b in basis]
def C(x):
    a,b,c,d=parts(x)
    return add(a,c if dot(c,c)>=dot(d,d) else d)
def R(x): return sub(x,C(x))
def main():
    for i,b in enumerate(basis):
        for j,v in enumerate(basis):
            assert (dot(v,b)==0)==(i!=j)
    counts=Counter()
    for x in product(range(-2,3),repeat=4):
        p=parts(x)
        assert tuple(map(sum,zip(*p)))==x
        for m in product((0,1),repeat=4):
            u=tuple(sum(t*k for t,k in zip(row,m)) for row in zip(*p))
            assert dot(u,sub(x,u))==0
            assert all(not k or part==Z for k,part in zip(m,parts(sub(x,u))))
            counts['fixed']+=1
        assert add(C(x),R(x))==x and dot(C(x),R(x))==0
        assert C(C(x))==C(x) and R(C(x))==Z
        counts['adaptive']+=1
        counts['C_after_R_nonzero']+=C(R(x))!=Z
        counts['R_after_R_changed']+=R(R(x))!=R(x)
    print(dict(counts))
    x=(2,-2,1,-1)
    assert C(R(x))==R(x) and R(x)!=Z
    assert dot(C(x),R((1,-1,2,-2)))==4
    for k in (F(0),F(1,10),F(1,4),F(1,2),F(1)):
        def soft(z): return ((1-k)*z[0],k*z[1])
        for v in product(range(-2,3),repeat=2):
            u=soft(v); r=sub(v,u)
            assert soft(r)==sub(u,soft(u))==scale(v,k*(1-k))
            assert dot(u,r)==k*(1-k)*dot(v,v)
        print('mix',k,'overlap ratio',k*(1-k))
    # All half-integer matrices on a fixed entry grid. Check the two defects.
    n=Counter()
    for a,b,c,d in product([F(i,2) for i in range(-2,3)],repeat=4):
        M=((a,c),(b,d))
        Q=((1-a,-c),(-b,1-d))
        D=tuple(dot(u,v) for u in ((a,b),(c,d)) for v in Q)
        K=tuple(dot(u,v) for u in M for v in Q)
        zero=(0,)*4
        assert (K==zero)==(D==zero and b==c)
        n['all']+=1
        n['idempotent']+=D==zero
        n['orthogonal']+=K==zero
        n['same_input_zero']+=K[0]==K[3]==0 and K[1]+K[2]==0
    print(dict(n))
    # 2C-I is a quarter turn.
    for a,b in product(range(-2,3),repeat=2):
        v=(a,b);u=(F(a-b,2),F(a+b,2))
        assert dot(u,sub(v,u))==0
    # Nonlinear conditional mean E[Y|X] = X^2.
    terms=[x*x*e for x,e in product((-2,-1,1,2),(-1,1))]
    assert sum(terms)==0 and all(terms)
    print('conditional mean products',terms)
    print('All checks passed.')
if __name__=='__main__': main()
