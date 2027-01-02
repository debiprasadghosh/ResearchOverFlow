"""JEBRA037. Python 3.10+ with assertions, standard library only."""
from itertools import combinations,product
from fractions import Fraction as F
from collections import Counter
I=range(4)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def bias(a,b,g):return (a,a+b,a+2*b+g,a+3*b+g)
def rank(rows):
    rows=[list(map(F,r)) for r in rows]
    k=0
    for j in range(3):
        p=next((i for i in range(k,len(rows)) if rows[i][j]),None)
        if p is None:continue
        rows[k],rows[p]=rows[p],rows[k]
        row=[x/rows[k][j] for x in rows[k]]
        for i in range(k+1,len(rows)):
            rows[i]=[x-rows[i][j]*y for x,y in zip(rows[i],row)]
        k+=1
    return k
basis=list(zip(*(bias(*t) for t in [(1,0,0),(0,1,0),(0,0,1)])))
gaps=list(combinations(I,2))
def unit(i):return tuple(int(j==i) for j in I)
def contrast(i,j):return tuple(b-a for a,b in zip(unit(i),unit(j)))
L=(1,-1,-1,1)
def checks():
    trials=Counter()
    for t in product(range(-3,4),repeat=3):
        z=bias(*t)
        assert dot(L,z)==0
        for i,j,k in combinations(I,3):
            assert z[j]-z[i]+z[k]-z[j]+z[i]-z[k]==0
        trials['maps']+=1
        trials['nonzero']+=any(z)
        trials['endpoints pass']+=z[0]==z[3]==0
        trials['hidden gap']+=z[0]==z[3]==0 and z[1]!=z[2]
    print(trials)
    assert tuple(trials[k] for k in ("maps","nonzero","endpoints pass","hidden gap"))==(343,342,3,2)
    for size in range(5):
        counts=Counter()
        for anchors in combinations(I,size):
            rows=[basis[i] for i in anchors]
            for name,group in [('point',list(map(unit,I))),('gap',[contrast(*p) for p in gaps]),('invariant',[L])]:
                for w in group:
                    target=tuple(dot(w,col) for col in zip(*basis))
                    known=rank(rows+[target])==rank(rows)
                    # Independent check: look for an invisible perturbation
                    # changing this target in a finite set of witnesses.
                    witness=any(all(z[i]==0 for i in anchors) and dot(w,z)
                        for z in (bias(*t) for t in product(range(-3,4),repeat=3)))
                    assert known== (not witness)
                    counts[name]+=known
        print(size,counts)
        assert (counts["point"],counts["gap"],counts["invariant"])==[(0,0,1),(4,0,4),(12,10,6),(16,24,4),(4,6,1)][size]
    # Noise corners, in units of epsilon. Opposite corners attain both bounds.
    for w in [(1,-2,1),(-1,1)]:
        vals=[dot(w,e) for e in product((-1,1),repeat=len(w))]
        assert max(vals)==-min(vals)==sum(map(abs,w))
    # Four bounded errors bounded by epsilon imply |closure| <= 4 epsilon.
    assert max(abs(dot(L,e)) for e in product((-1,1),repeat=4))==4
    print("All checks passed.")
if __name__=='__main__':checks()
