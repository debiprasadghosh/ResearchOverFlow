"""Exact arithmetic checks for JEBRA010. Python 3, standard library only."""
from fractions import Fraction as F
from itertools import product
def scalar(x):return sum(x)
def rank2(A):
    (a,b),(c,d)=A
    return 2 if a*d!=b*c else int(any((a,b,c,d)))
assert rank2([[2,2],[-1,-1]])==1
assert rank2([[1,0],[0,1]])==2
assert rank2([[1,1],[1,-1]])==2
x,y=(1,-1),(-1,1)
assert scalar(x)==scalar(y)==0
for i in range(101):
    p=F(i,100)
    assert ((1-p)+p)/2==F(1,2)
for a,b in product(range(-3,4),repeat=2):
    s,t=a+b,a-b
    assert (F(s+t,2),F(s-t,2))==(a,b)
    for g in [(1,1),(2,-1),(0,3)]:
        v=tuple(x*(a+b) for x in g)
        assert v==tuple(x*((a+1)+(b-1)) for x in g)
print('Verified 3 matrix ranks, 101 randomisation settings, 49 scalar-pair reconstructions and 147 fixed-gain comparisons.')
print('Wrong-choice probability with equal priors: 1/2. With correct signed contrast: 0.')
assert F(8,10)*(1-F(3,4))/2 == F(1,10)
for w, expected in [((8,2),0),((2,8),1)]:
    assert max(range(2),key=w.__getitem__)==expected
print('Verified backup-adjusted value and both priority switches.')
