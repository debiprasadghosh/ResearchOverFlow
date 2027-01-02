"""JEBRA040. Python 3.10+, assertions enabled. No dependencies."""
from itertools import product
from collections import Counter
bits=(0,1)
states=list(product(bits,repeat=2))
inputs=list(product(bits,repeat=3))
def command(p,d,h):
    if h:return 'Hold'
    return 'Ask' if d else ('A','B')[p]
def modular(s,u):
    p,k=s
    r,f,h=u
    k=k^f
    y=r^k
    d=p^y
    return (y,k),(p,y,d,command(p,d,h))
def merged(s,u):
    p,last=s
    r,f,h=u
    d=last^r^f
    y=p^d
    return (y,r),(p,y,d,command(p,d,h))
def encode(s):
    p,k=s
    return p,p^k
def action(s,u):
    return modular(s,u)[1][-1]
def optimum(m):
    # Optimistic one-step encoder given the full previous state.
    best=32
    for code in product(range(m),repeat=4):
        mistakes=0
        for u in inputs:
            for msg in set(code):
                hist=Counter(action(s,u) for s,c in zip(states,code) if c==msg)
                mistakes+=sum(hist.values())-max(hist.values())
        best=min(best,mistakes)
    return best
if __name__=='__main__':
    for s,u in product(states,inputs):
        a,out=modular(s,u)
        b,out2=merged(encode(s),u)
        assert b==encode(a) and out==out2
    assert {modular((0,0),u)[0] for u in inputs}==set(states)
    assert len({tuple(action(s,u) for u in inputs) for s in states})==4
    vals=[optimum(m) for m in range(1,5)]
    print("Minimum command mistakes per 32 cases for 1 to 4 messages",vals)
    assert vals==[8,4,2,0]
    totals=Counter()
    for seq in product(inputs,repeat=4):
        a=b=(0,0)
        last=0
        prev_raw=0
        for t,u in enumerate(seq,1):
            r,f,h=u
            a,out=modular(a,u)
            b,out2=merged(b,u)
            assert out==out2 and b==encode(a)
            # Keep last raw only. Detect every change and default to A on stability.
            d=last^r^f
            assert d==out[2]
            totals[t,'one']+=command(0,d,h)!=out[-1]
            # Delete calibration and treat all raw labels as already corrected.
            totals[t,'delete']+=command(prev_raw,prev_raw^r,h)!=out[-1]
            totals[t,'all']+=1
            last=prev_raw=r
    for t in range(1,5):
        print(t,totals[t,'one'],totals[t,'delete'],totals[t,'all'])
        assert totals[t,'one']==(0 if t==1 else 512)
    assert sum(action(s,u)!=action(s,(u[0],1-u[1],u[2])) for s,u in product(states,inputs))==16
    assert sum(totals[t,"delete"] for t in range(1,5))==4864
    assert sum(totals[t,"one"] for t in range(1,5))==1536
    assert sum(totals[t,"all"] for t in range(1,5))==16384
    print("All checks passed.")
