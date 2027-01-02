"""JEBRA036. Python 3.10+, assertions enabled. No external packages."""
from itertools import product,combinations
from collections import Counter
edges=((0,1),(1,2),(2,0),(1,3),(3,0),(2,3))
errors=(-3,-2,-1,1,2,3)
def gaps(x):
    return tuple(x[j]-x[i] for i,j in edges)
def loops(y):
    a,b,c,d,e=y[:5]
    return (a+b+c,a+d+e)+((y[5]-c+e,) if len(y)==6 else ())
def candidates(y):
    s=loops(y)
    if not any(s):return []
    out=[]
    for j in range(len(y)):
        col=loops(tuple(int(i==j) for i in range(len(y))))
        delta=next(v*w for v,w in zip(s,col) if w)
        if tuple(delta*w for w in col)==s:out.append((j,delta))
    return out
def change(y,j,v):
    return tuple(w+(v if i==j else 0) for i,w in enumerate(y))
def independent(y):
    # Reconstruct from AB, CA, DA, then verify all reported gaps.
    n=len(y)
    return [(j,v) for j in range(n) for v in errors
            if (z:=change(y,j,-v))==gaps((0,z[0],-z[2],-z[4]))[:n]]
if __name__=='__main__':
    for n in (5,6):
        c=Counter()
        for b,d,e in product(range(-2,3),repeat=3):
            truth=gaps((0,b,d,e))
            for j,v in product(range(n),errors):
                y=change(truth,j,v)
                pool=candidates(y[:n])
                assert pool==independent(y[:n]) and (j,v) in pool
                c['trials']+=1
                c['unique' if len(pool)==1 else 'ambiguous']+=1
                guess=change(y[:n],pool[0][0],-pool[0][1])
                assert not any(loops(guess))
                c['first wrong']+=guess!=truth[:n]
                if len(pool)>1:
                    c['queries']+=1
                    pool=candidates(y)
                assert pool==[(j,v)] and change(y,j,-v)==truth
        print(n,c)
        assert c['unique']==(750 if n==5 else 4500)
        assert c["first wrong"]==(1500 if n==5 else 0) and c["queries"]==(3000 if n==5 else 0)
    stress=Counter()
    for i,j in combinations(range(6),2):
        for a,b in product(errors,repeat=2):
            y=change(change((0,)*6,i,a),j,b)
            pool=candidates(y)
            assert pool==independent(y)
            if pool:
                assert len(pool)==1
                k,v=pool[0]
                z=change(y,k,-v)
                assert not any(loops(z)) and any(z)
                stress['false repair']+=1
            else:
                assert any(loops(y))
                stress['outside model']+=1
    print(stress)
    assert sum(stress.values())==540
    assert stress["false repair"]==72 and stress["outside model"]==468
    print("All checks passed.")
