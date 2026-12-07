"""Python 3. Analytical payload audit. No GPU timings or neural recordings."""
from itertools import product
def payload(widths,policy="left"):
    widths=list(widths)
    assert widths and not len(widths)&(len(widths)-1)
    total=0
    while len(widths)>1:
        parents=[]
        for l,r in zip(widths[::2],widths[1::2]):
            sent=r if policy=="left" else min(l,r)
            total+=4*(sent**2+sent)
            parents.append(max(l,r))
        widths=parents
    return total
def all_costs(w):
    if len(w)==1:return [0]
    a,b=w[:len(w)//2],w[len(w)//2:]
    return [x+y+4*(s*s+s) for x in all_costs(a) for y in all_costs(b) for s in (max(a),max(b))]
for w in product([8,64],repeat=8):
    assert payload(w,"adaptive")==min(all_costs(w))
for w in [[8]*8,[64]+[8]*7,[8]*7+[64],[8,8,16,16,8,8,32,64],[64]*8]:
    print(w,payload(w),payload(w,"adaptive"))
for p in [.01,.05,.1]:
    print(p,[(n,1-(1-p)**n) for n in [8,256]])
