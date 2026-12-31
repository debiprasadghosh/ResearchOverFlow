"""Reproduce JEBRA012 with exact arithmetic. Run with Python 3."""
from fractions import Fraction as F
from itertools import product
bits=(0,1)
pairs=list(product(bits,repeat=2))
def joint(q):
    for y,c,a,b,h in product(bits,repeat=5):
        pa,pb=(F(9,10),F(6,10))[::1-2*c]
        yield y,c,a,b,h,F(1,4)*(pa if a==y else 1-pa)*(pb if b==y else 1-pb)*(q if h==c else 1-q)
def check(q):
    rows=list(joint(q))
    assert sum(r[-1] for r in rows)==1
    def score(f):
        return sum(p for y,c,a,b,h,p in rows if f(a,b,h)==y)
    fixed=max(score(lambda a,b,h:rule[pairs.index((a,b))]) for rule in product(bits,repeat=4))
    gate=score(lambda a,b,h:(a,b)[h])
    optimal=sum(max(sum(p for y,c,a,b,h,p in rows if (a,b,h,y)==(i,j,k,z)) for z in bits) for i,j,k in product(bits,repeat=3))
    assert fixed==F(3,4) and gate==F(6,10)+F(3,10)*q
    assert optimal==max(gate,F(3,2)-gate)
    agree=sum(r[-1] for r in rows if r[2]==r[3])
    assert agree==F(58,100)
    return fixed,gate,optimal
if __name__=='__main__':
    for n in range(101):
        ans=check(F(n,100))
        if n in (30,50,60,80,100):
            print(n/100, *(float(z) for z in ans))
    assert (F(6,10)+F(3,10)*F(8,10)-F(75,100)-F(4,100))==F(5,100)
    print('Passed 101 context accuracies, each with all 16 fixed policies and all 32 joint events.')
if __name__=='__main__':
    rows=list(joint(F(4,5)))
    gross=sum(p for y,c,a,b,h,p in rows if (a,b)[h]==y)-F(3,4)
    checks=sum(p for y,c,a,b,h,p in rows if a!=b)
    net=gross-checks*F(4,100)
    assert (gross,checks,net)==(F(9,100),F(42,100),F(732,10000))
    print('Gross gain, check probability, net gain:',gross,checks,net)
