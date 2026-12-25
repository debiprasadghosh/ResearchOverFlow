"""Checks for The Consciouslet, Sections 10.9–10.12. Python 3.10+."""
from fractions import Fraction as F
from itertools import combinations
from math import comb, exp, log, sqrt
from statistics import mean
def read(v,i):
    return mean(v[:i]+v[i+1:])
def pattern(n,high):
    return [1 if i in high else -1 for i in range(n)]
def code(signs,m,d):
    return [m+d*s for s in signs]
m,d=F(51,100),F(45,1000)
u=code([1,-1,1,-1],m,d)
v=u[::-1]
assert mean(u)==mean(v)==m
assert (read(u,0),read(v,0))==(F(495,1000),F(525,1000))
assert all((read(u,i)>F(1,2))!=(read(v,i)>F(1,2)) for i in range(4))
print('Retained energy',float(m*m/(m*m+d*d)))
for n in [4,6,8,10,12,14,16]:
    mu=F(1,2)+d/(2*(n-1))
    responses=set()
    for high in combinations(range(n),n//2):
        scores=code(pattern(n,high),mu,d)
        total=sum(scores)
        assert total==n*mu
        decisions=tuple(2*(total-x)>n-1 for x in scores)
        assert decisions==tuple(i not in high for i in range(n))
        responses.add(decisions)
    assert len(responses)==comb(n,n//2)
    print(n,len(responses),(len(responses)-1).bit_length())
for s in [.5,1]:
    crossing=log(1.5)/(4**s)
    print('order',s,'tie',crossing)
    for t in [0,.15,.25]:
        vec=[float(m)+(-1)**i*float(d)*exp(-t*4**s) for i in range(4)]
        assert abs(sum(vec)-2.04)<1e-12
        assert (read(vec,0)>.5)==(t>crossing)
        print(t,round(read(vec,0),6))
