"""JEBRA016. Exhaustive finite examples, Python 3.10+, no dependencies.
Run with assertions enabled: python JEBRA016_Checks_V1.py
"""
from collections import Counter
from itertools import combinations_with_replacement, product
from fractions import Fraction as F

def sign(x):
    return (x>0)-(x<0)

def classify(lo,hi,c):
    return (lo>0 or hi<0, lo>c or hi<c)

def truth(lo,hi,t):
    signs={sign(x-t) for x in range(lo,hi+1)}
    return len(signs)==1 and 0 not in signs

def audit(c):
    out=Counter()
    for lo,hi in combinations_with_replacement(range(-8,9),2):
        pair=classify(lo,hi,c)
        assert pair==(truth(lo,hi,0),truth(lo,hi,c))
        out[pair]+=1
    return [out[p] for p in [(True,True),(True,False),(False,True),(False,False)]]

def main():
    print('Columns: both, direction only, choice only, neither')
    for c in (0,1,3,5,8):
        counts=audit(c)
        assert sum(counts)==153
        print('threshold',c,counts)
    clean=Counter()
    for lo,hi in combinations_with_replacement(range(-8,9),2):
        if not {lo,hi} & {0,3}:
            clean[classify(lo,hi,3)]+=1
    print("no endpoint on 0 or 3", [clean[k] for k in [(True,True),(True,False),(False,True),(False,False)]])
    # Same local slope at zero, opposite rankings for a unit move at c=3.
    assert 2-3<0<2+2-3
    print('Crossed test, threshold 3')
    for lo,hi in product((-1,1),(2,4)):
        assert classify(lo,hi,3)==(lo==1,hi==2)
        print((lo,hi),classify(lo,hi,3))
    # Matched interventions that erase a known endpoint distinction.
    assert classify(1,2,3)==(True,True)
    assert classify(-1,2,3)==(False,True)
    assert classify(1,4,3)==(True,False)
    assert classify(-1,4,3)==(False,False)
    # Given an equally likely gain of 1 or 5, learn the gain perfectly.
    for c in (0,3,6):
        vals=[1-c,5-c]
        evpi=sum(max(0,v) for v in vals)*F(1,2)-max(0,sum(vals)*F(1,2))
        assert evpi==int(c==3)
        print('perfect information value at',c,evpi)
    # Fixed-length, one-way, exact pre-goal messages with no side information.
    X=list(range(-8,9))
    cuts=[F(2*x+1,2) for x in X[:-1]]
    rows={x:tuple(x>c for c in cuts) for x in X}
    for x,y in product(X,repeat=2):
        if x<y:
            cut=F(2*x+1,2)
            assert rows[x][cuts.index(cut)]!=rows[y][cuts.index(cut)]
    assert len(set(rows.values()))==17
    print('distinct response profiles',len(set(rows.values())),
          'bits', (len(set(rows.values()))-1).bit_length())
    # A 16-cut threshold profile distinguishes every possible integer interval.
    profiles={tuple((lo>c)-(hi<c) for c in cuts)
              for lo,hi in combinations_with_replacement(X,2)}
    assert len(profiles)==153
    print('distinct interval profiles',len(profiles),'bits',(len(profiles)-1).bit_length())
    print('All assertions passed.')
if __name__=='__main__':
    main()
