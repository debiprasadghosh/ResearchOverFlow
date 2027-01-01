"""JEBRA015. Python 3.10+ standard library. Run without arguments."""
from itertools import product
from collections import Counter
choices=((3,3),(1,0),(0,1),(1,-1))
signs=(-1,1)
def dot(cs,x):
    return sum((a-b)*v for (a,b),v in zip(cs,x))
def answer(d):
    return (d>0)-(d<0)
def bounds(cs):
    return [sum(abs(a-b) for a,b in cs[k:]) for k in range(5)]
def local(cs):
    # Each owner supplies a signed coefficient tagged by the same envelope ID.
    msgs=[dict(enumerate(v)) for v in zip(*cs)]
    tail=[0]*5
    for i in reversed(range(4)):
        tail[i]=tail[i+1]+abs(msgs[0][i]-msgs[1][i])
    return tail
def read(m,cs,x,B):
    for k,v in enumerate(x):
        if abs(m)>B[k]:
            return k,answer(m)
        m+=dot([cs[k]],[v])
    return 4,answer(m)
def integrated(m,cs,x):
    # Cached signed difference magnitudes, updated by removing the observed term.
    radius=sum(abs(a-b) for a,b in cs)
    for k,((a,b),v) in enumerate(zip(cs,x)):
        if abs(m)>radius:
            return k,answer(m)
        m+=(a-b)*v
        radius-=abs(a-b)
    return 4,answer(m)
def separate(m,cs,x,B):
    for k in range(4):
        d=m+dot(cs[:k],x[:k])
        if d>B[k] or d< -B[k]:
            return k,answer(d)
    return 4,answer(m+dot(cs,x))
def run():
    c={i:Counter() for i in ('full','margin2','box','integrated','distributed','separate')}
    n=prefix=0
    for cs in product(choices,repeat=4):
        B=bounds(cs)
        box=[sum(abs(a)+abs(b) for a,b in cs[k:]) for k in range(5)]
        assert B==local(cs)
        for m in range(1,9):
            for k in range(5):
                for y in product(signs,repeat=k):
                    d=m+dot(cs[:k],y)
                    outcomes=[d+dot(cs[k:],z) for z in product(signs,repeat=4-k)]
                    assert (min(outcomes),max(outcomes))==(d-B[k],d+B[k])
                    assert (abs(d)>B[k])==(min(outcomes)>0 or max(outcomes)<0)
                    prefix+=1
            for x in product(signs,repeat=4):
                n+=1
                truth=answer(m+dot(cs,x))
                res=[(4,truth),read(m,cs,x,[1]*5),read(m,cs,x,box),
                     integrated(m,cs,x),read(m,cs,x,local(cs)),separate(m,cs,x,B)]
                assert res[3]==res[4]==res[5]
                for name,(k,p) in zip(c,res):
                    c[name].update(reads=k,early=int(k<4),errors=int(p!=truth),
                                   ties_missed=int(p!=truth and truth==0),at_start=int(k==0))
                    if name!='margin2':
                        assert p==truth
    print('cases',n,'prefixes',prefix)
    for name,row in c.items():
        print(name,dict(row),'mean reads',row['reads']/n)
    # Incorrectly merge distinct IDs. A=2+3x, B=3y.
    assert 2>abs(3-3) and 2+3*(-1)-3*1==-4
    print('False match counterexample verified.')
if __name__=='__main__':
    run()
