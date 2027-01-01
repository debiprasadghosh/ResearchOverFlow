"""JEBRA022. Python 3.10+, exact arithmetic. Run without -O."""
from fractions import Fraction as F
from itertools import product,combinations
from collections import Counter,defaultdict
from functools import lru_cache
S=(1,2,3,4)
L=(0,1,-1,1)
U=((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,1,0,0),(0,1,1,0))
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def mul(x):return tuple(a*b for a,b in zip(x,S))
def inv(x):return tuple(F(a,b) for a,b in zip(x,S))
def sub(x,c,y):return tuple(a-c*b for a,b in zip(x,y))
def ip(x,y):return dot(x,mul(y))
def sq(x):return ip(x,x)
def strip(x,v):return sub(x,F(ip(x,v),sq(v)),v)
Z=inv(L)
@lru_cache(None)
def basis(A):
    V=[]
    for i in A:
        v=U[i]
        for w in V:v=strip(v,w)
        assert sq(v)>0
        V.append(v)
    return V
def rem(x,A):
    for v in basis(A):x=strip(x,v)
    return x
def cg(b):
    # Two iterations, or exact convergence. Keep all generated directions.
    r=b;p=b;V=[]
    for _ in range(2):
        if dot(r,r)==0:break
        V.append(p)
        t=sub(r,F(dot(r,r),sq(p)),mul(p))
        p=sub(t,-F(dot(t,t),dot(r,r)),p)
        r=t
    if len(V)==2:assert ip(*V)==0
    a=inv(b);z=Z
    for v in V:a,z=strip(a,v),strip(z,v)
    return a,z
def audit(Uorder,loose=False):
    rows=defaultdict(Counter);n=0
    for b in product(range(-2,3),repeat=4):
        if not any(b):continue
        n+=1
        true=dot(b,Z)
        assert true==dot(L,inv(b))
        def calc(a,z):
            est=true-ip(a,z)
            q=(sq(a)+slack)*sq(z)
            assert (true-est)**2<=q
            return sq(a),q,est
        root=inv(b)
        slack=dot(b,b)-sq(root) if loose else 0
        @lru_cache(None)
        def rec(A):
            # Selector uses the two starting squared norms and projected data.
            energy,dual,est=sq(root)+slack,sq(Z),F(0)
            for v in basis(A):
                a,g,n=dot(b,v),dot(L,v),sq(v)
                energy-=F(a*a,n)
                dual-=F(g*g,n)
                est+=F(a*g,n)
            report=energy-slack,energy*dual,est
            assert report==calc(rem(root,A),rem(Z,A))
            return report
        options=list(combinations(Uorder,2))
        def grow(j):
            A=()
            for _ in range(2):
                i=min((i for i in Uorder if i not in A),key=lambda i:rec(A+(i,))[j])
                A=A+(i,)
            return A
        choices={'static':tuple(sorted(Uorder,key=lambda i:rec((i,))[0])[:2]),
                 'energy':grow(0),'width':grow(1),
                 'pair E':min(options,key=lambda A:rec(A)[0]),
                 'pair B':min(options,key=lambda A:rec(A)[1])}
        results={k:rec(A) for k,A in choices.items()}
        results['CG']=calc(*cg(b))
        results['cached dual']=(None,F(0),dot(b,Z))
        assert results['pair E'][0]<=results['energy'][0]
        assert results['pair B'][1]<=results['width'][1]
        for j in ('energy','width'):
            E,q,y=results[j]
            other=results['width' if j=='energy' else 'energy']
            for t in (F(-1,2),F(1,2)):
                if (y-t)**2>q and (other[2]-t)**2<=other[1]:
                    rows['width']['only '+j]+=1
                    if j=='width' and b[0]>0 and E>other[0] and rows['width']['printed']==0:
                        print('example',b,t,true,choices,results)
                        rows['width']['printed']=1
        for name,(E,q,y) in results.items():
            if E is not None:rows[name]['energy']+=E
            rows[name]['width2']+=q
            for t in (F(-1,2),F(1,2)):
                ok=(y-t)**2>q
                if ok:assert (y-t)*(true-t)>0
                rows[name]['certified']+=ok
                rows[name]['wrong forced']+=int((y>t)!=(true>t))
                rows[name]['ties']+=true==t
    if Uorder[0]==0 and not loose: assert (rows['width']['only energy'],rows['width']['only width'])==(12,64)
    assert n==624
    if loose:
        expected=[(172,161),(224,124),(342,155),(220,122),(330,153),(368,34),(1218,0)]
    elif Uorder[0]==0:
        expected=[(732,161),(812,124),(864,116),(818,122),(866,111),(1074,34),(1218,0)]
    else:
        expected=[(690,160),(818,122),(864,116),(824,120),(866,111),(1074,34),(1218,0)]
    assert [(rows[k]['certified'],rows[k]['wrong forced']) for k in
            ('static','energy','width','pair E','pair B','CG','cached dual')]==expected
    print('method | strict certificates | forced errors | ties | mean squared state error | mean squared radius')
    for k,r in rows.items():
        print(k,r['certified'],r['wrong forced'],r['ties'],('n/a' if k=='cached dual' else float(r['energy']/n)),float(r['width2']/n))
    print("unique certificates",rows["width"]["only energy"],rows["width"]["only width"])
    return rows
if __name__=='__main__':
    for seq in (tuple(range(6)),tuple(reversed(range(6)))):
        print('order',seq)
        audit(seq)
    print('Conservative load bound')
    audit(tuple(range(6)),True)
    print('All assertions passed.')
