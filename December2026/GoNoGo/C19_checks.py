"""C19 algebra checks. Standard Python 3, no training or timing benchmark."""
from itertools import product
from fractions import Fraction as F
from functools import reduce

def add(a,b):
    return tuple(x+y for x,y in zip(a,b))

def mul(c,v):
    return tuple(c*x for x in v)

def compose(u,v):
    # u is chronologically earlier. Each map is z -> d + g*z.
    d,g=u
    e,h=v
    return add(d,mul(g,e)),g*h

def apply(u,z):
    d,g=u
    return add(d,mul(g,z))

def balanced(xs):
    if len(xs)==1: return xs[0]
    m=len(xs)//2
    return compose(balanced(xs[:m]),balanced(xs[m:]))

def tests():
    alphabet=list(product(((1,0),(0,1)),(F(1,2),F(1,4))))
    for visits in product(alphabet,repeat=6):
        z=(F(2),F(-1))
        serial=z
        for op in reversed(visits):
            serial=apply(op,serial)
        assert apply(balanced(visits),z)==serial
        assert reduce(compose,visits)==balanced(visits)
    assert balanced([((1,0),F(1,2)),((0,1),F(1,4))])==((1,F(1,2)),F(1,8))
    print('Six-visit sequences checked:',len(alphabet)**6)
    # Randomly permuted options. Each old scalar is 1. The later objective is a coordinate.
    options=((1,0),(0,1))
    for choices in product((0,1),repeat=2):
        scalar=vector=0
        for flip,goal in product((0,1),repeat=2):
            values=(options[flip],options[1-flip])
            assert tuple(map(sum,values))==(1,1)
            scalar+=values[choices[goal]][goal]
            vector+=max(x[goal] for x in values)
        assert (scalar,vector)==(2,4)
    print('Late preference: best scalar-only 2/4, vector 4/4; all four rules checked')
    # Rows are recipients, columns are independently varied outcome components.
    det=lambda a,b,c,d:a*d-b*c
    assert det(2,1,1,3)==5
    assert all(det(a*x,a*y,b*x,b*y)==0 for a,b,x,y in product(range(-2,3),repeat=4))
    print('Illustrative determinant 5; rank-one controls checked:',5**4)
if __name__=='__main__':
    tests()
