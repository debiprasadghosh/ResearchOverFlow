"""Exact examples for JEBRA029. Standard library, Python 3.10+, assertions on."""
from fractions import Fraction as F
from itertools import product, accumulate
from collections import Counter
from math import comb

def bridges(n):
    for steps in product((-1,1),repeat=2*n):
        if sum(steps)==0:
            yield tuple(accumulate(steps,initial=0))

def safe_count(n,b):
    states=Counter({0:1})
    for _ in range(2*n):
        nxt=Counter()
        for j,v in states.items():
            for k in (j-1,j+1):
                if abs(k)<=b:
                    nxt[k]+=v
        states=nxt
    return states[0]

def read(atoms,c):
    return tuple(sum(t*a for t,a in zip(row,c)) for row in zip(*atoms))

def permit(record,requested,active,hold,revoked):
    return record==requested==active and not hold and not revoked

if __name__=='__main__':
    paths=list(bridges(4))
    assert len(paths)==comb(8,4)
    hits=[sum(abs(x[t])>1 for x in paths) for t in range(1,8)]
    assert hits==[0,30,10,34,10,30,0]
    print("Single intermediate probe risk",F(sum(hits),7*len(paths)))
    for b in range(5):
        counts=[sum(any(abs(x[t])>b for t in times) for x in paths)
                for times in [(8,),(4,8),range(1,9)]]
        assert counts[-1]==70-safe_count(4,b)
        print('tolerance',b,'end, midpoint+end, all:',counts)
    for n in range(1,9):
        assert safe_count(n,1)==2**n
        print('pairs',n,'outside at least once',comb(2*n,n)-2**n,'of',comb(2*n,n))
    # A nested call with equal and opposite writes restores the final state.
    def nested(h,depth,exposed):
        exposed.append(h+1)
        if depth>1:
            nested(h+1,depth-1,exposed)
        exposed.append(h)
    trace=[]
    nested(0,4,trace)
    assert trace==[1,2,3,4,3,2,1,0]
    old=((1,400),(3,440))
    new=((1,408),(3,448))
    c=(F(1,2),F(1,2))
    assert read(old,c)==(2,420) and read(new,c)==(2,428)
    assert read(new,(F(7,10),F(3,10)))==(F(8,5),420)
    # Independent enumeration of all release requests for an archived A record.
    allowed=[]
    for request,active,hold,revoked in product('AB','AB',(False,True),(False,True)):
        if permit('A',request,active,hold,revoked):
            allowed.append((request,active,hold,revoked))
    assert allowed==[('A','A',False,False)]
    print("All checks passed.")
