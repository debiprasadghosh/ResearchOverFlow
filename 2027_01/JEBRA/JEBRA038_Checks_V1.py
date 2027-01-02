"""JEBRA038. Python 3.10+ with assertions enabled. One tick is 0.1 mm."""
from collections import Counter
from itertools import combinations, product
def intervals(centres,local=1,shared=1):
    pieces=[]
    for a,b in combinations(centres,2):
        lo,hi=max(a,b)-local,min(a,b)+local
        if lo<=hi:pieces.append((lo-shared,hi+shared))
    return sorted(set(pieces))
def decide(parts):
    if not parts:return 'conflict'
    if min(a for a,b in parts)>=0:return True
    if max(b for a,b in parts)<0:return False
    return None
def vote(values):
    return sum(v>=0 for v in values)>len(values)//2
def score(totals,name,choice,truth):
    totals[name]['withhold' if choice is None else 'correct' if choice==truth else 'wrong']+=1
if __name__=='__main__':
    assert intervals([-3,0,3],2,0)==[(-2,-1),(1,2)]
    assert intervals([-3,0,3],2,1)==[(-3,0),(0,3)]
    assert decide(intervals([-6,0,6]))=='conflict'
    # Endpoints are integers. Integer points and half steps cover every
    # endpoint and each open unit cell in the continuous feasible set.
    for z in product(range(-6,7),repeat=3):
        pieces=intervals(z)
        ys=[j for j in range(-14,15) if sum(abs(j-2*v)<=2 for v in z)>=2]
        expanded={j+d for j in ys for d in range(-2,3)}
        assert expanded=={j for a,b in pieces for j in range(2*a,2*b+1)}
    names=['copy vote','root vote','ignore shared','full']
    totals={name:Counter() for name in names}
    patterns={}
    for x,b,e,f,u,j in product(range(-4,5),range(-1,2),range(-1,2),range(-1,2),range(-6,7),range(3)):
        z=[x+b+e,x+b+f]
        z.insert(j,u)
        parts=intervals(z)
        assert any(a<=x<=h for a,h in parts)
        actions=[vote(z+[z[0],z[0]]),vote(z),decide(intervals(z,shared=0)),decide(parts)]
        for name,action in zip(names,actions):score(totals,name,action,x>=0)
        patterns.setdefault(tuple(z),set()).add(x>=0)
    for name,t in totals.items():
        print(name,dict(t))
        assert sum(t.values())==9477
    assert totals['full']['wrong']==0
    assert all((decide(intervals(z)) is None)==(len(labels)==2) for z,labels in patterns.items())
    print('Distinct observed triples',len(patterns),'with both true labels',sum(len(v)==2 for v in patterns.values()))
    assert [totals[k]['wrong'] for k in names]==[2190,936,306,0]
    assert totals['full']['correct']==5733 and len(patterns)==1693
    assert sum(len(v)==2 for v in patterns.values())==442
    print('All checks passed.')
