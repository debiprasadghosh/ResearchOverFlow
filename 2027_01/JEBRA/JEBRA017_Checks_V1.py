"""Exact tests for JEBRA017. Python 3.10+, standard library. Use assertions."""
from itertools import product, combinations
from collections import Counter,defaultdict
from fractions import Fraction as F
ring=[(i,(i+1)%5) for i in range(5)]
chords=[(i,i+2) for i in range(3)]
def compatible(rows):
    adj=defaultdict(list)
    for (i,j),y in rows:
        adj[i].append((j,y))
        adj[j].append((i,-y))
    x={}
    for start in range(5):
        if start in x: continue
        x[start]=0
        todo=[start]
        while todo:
            i=todo.pop()
            for j,y in adj[i]:
                if j in x:
                    if x[j]!=x[i]+y: return False
                else:
                    x[j]=x[i]+y
                    todo.append(j)
    return True
def signature(y,k):
    return (sum(y[:5]),)+tuple(y[i]+y[i+1]-y[5+i] for i in range(k))
def main():
    hist=Counter()
    for y in product(range(-2,3),repeat=5):
        rows=list(zip(ring,y))
        assert all(compatible(rows[:i]+rows[i+1:]) for i in range(5))
        assert compatible(rows)==(sum(y)==0)
        hist[abs(sum(y))]+=1
    print('absolute cycle sum histogram',sorted(hist.items()))
    print('exact',hist[0],'inconsistent',sum(hist.values())-hist[0])
    for tol in [F(0),F(1,5),F(2,5),F(1)]:
        print('per-edge tolerance',tol,'accepted',sum(n for h,n in hist.items() if h<=5*tol))
    extras=chords+[(3,0),(4,1)]
    for k in range(6):
        good=total=0
        for pick in combinations(extras,k):
            edges=ring+list(pick)
            total+=1
            counts=[]
            for e in range(len(edges)):
                rows=list(zip(edges,[int(i==e) for i in range(len(edges))]))
                counts.append(sum(compatible(rows[:i]+rows[i+1:]) for i in range(len(edges))))
            good+=int(max(counts)==1)
        print("extra links",k,"successful designs",good,"of",total)
        assert (good>0)==(k>=3)
    for k in range(4):
        edges=ring+chords[:k]
        unique=Counter()
        for e in range(len(edges)):
            for delta in (-1,1):
                y=[delta*(i==e) for i in range(len(edges))]
                rows=list(zip(edges,y))
                assert not compatible(rows)
                candidates=[i for i in range(len(edges)) if compatible(rows[:i]+rows[i+1:])]
                matches=[i for i in range(len(edges)) if any(signature([s*(j==i) for j in range(len(edges))],k)==signature(y,k) for s in (-1,1))]
                assert candidates==matches and e in candidates
                unique[len(candidates)]+=1
        print('chords',k,'candidate count -> signed cases',dict(sorted(unique.items())))
    for pair in combinations(range(8),2):
        assert not compatible(list(zip(ring+chords,[int(i in pair) for i in range(8)])))
    # Two errors in the ring can perfectly mimic a single error.
    for i,j in combinations(range(8),2):
        for a,b in product((-1,1),repeat=2):
            y=[a*(u==i)+b*(u==j) for u in range(8)]
            for e in range(8):
                if e not in (i,j) and signature(y,3)==signature([int(u==e) for u in range(8)],3):
                    print('two faults mimic one (zero-based)',(i,a),(j,b),'mimic',(e,1))
                    return
    raise AssertionError
if __name__=='__main__':
    main()
    print('All checks passed.')
