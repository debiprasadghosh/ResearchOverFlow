"""JEBRA023. Exact rational checks. Python 3.10+ standard library, assertions on."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
H=F(3,4)
def trace(xs,mode,high=None):
    a=F(0); armed=True; flags=[]; levels=[]
    for i,x in enumerate(xs):
        h=H if high is None else high[i]
        a=(a+x)/2
        levels.append(a)
        if mode=='reset':
            if a>=h:
                flags.append(i+1);a=F(0)
        elif mode=='level':
            if a>=h:flags.append(i+1)
        else:
            if armed and a>=h:
                flags.append(i+1);armed=False
            elif not armed and a<mode*h:
                armed=True
    return flags,levels

def runs(xs,gap):
    # Episodes join high samples until gap consecutive quiet samples intervene.
    groups=[]
    for t,v in enumerate(xs,1):
        if v:
            if not groups or t-groups[-1][-1]>gap:groups.append([])
            groups[-1].append(t)
    return [[t for t in g if t-1 in g] for g in groups if any(t-1 in g for t in g)]

def main():
    out=Counter();miss=Counter();dups=Counter();episodes=Counter()
    modes=['level','reset',F(2,3),F(1,3)]
    for xs in product((0,1),repeat=12):
        flags={k:trace(xs,k)[0] for k in modes}
        assert flags['level']==[i+1 for i in range(1,12) if xs[i-1] and xs[i]]
        for k in modes:
            out[k]+=len(flags[k])
            assert set(flags[k])<=set(flags['level'])
        for gap in (1,2):
            valid=runs(xs,gap)
            episodes[gap]+=len(valid)
            assert flags[F(2,3) if gap==1 else F(1,3)]==[v[0] for v in valid]
            for k in modes:
                for event in valid:
                    n=len(set(event)&set(flags[k]))
                    miss[gap,k]+=n==0
                    dups[gap,k]+=max(n-1,0)
    print('eligible episodes',episodes)
    for k in modes:
        print(k,'requests',out[k],'(missed, extra) by gap',[(miss[g,k],dups[g,k]) for g in (1,2)])
        assert all(out[k]==episodes[g]-miss[g,k]+dups[g,k] for g in (1,2))
        print('12 highs',trace([1]*12,k)[0],'11011',trace([1,1,0,1,1],k)[0])
    for hs in ([H]*6+[H/2]*6,[H/2]*6+[H]*6):
        errors=Counter()
        for xs in product((0,1),repeat=12):
            a=u=v=F(0)
            for i,(x,h) in enumerate(zip(xs,hs)):
                a=(a+x)/2
                u=(u+F(x)/h)/2
                v=(v*hs[max(0,i-1)]+x)/(2*h)
                assert v==a/h
                target=a>=h
                for name,pred in [('fixed',a>=H),('naive',u>=1)]:
                    if pred!=target:errors[name,'extra' if pred else 'miss']+=1
                if i==6 and target and x==0 and a*2<hs[i-1]:errors['silent onset']+=1
        assert errors['fixed','miss']==9216
        assert (errors['naive','miss'],errors['naive','extra'])==((1024,0) if hs[0]==H else (0,2016))
        print('boundary',hs[0],hs[-1],errors)
    # A decreasing margin alone can remove a certificate.
    flags,levels=trace([1,1,0],F(2,3),[1,1,F(3,8)])
    assert flags==[3] and levels==[F(1,2),F(3,4),F(3,8)]
    print('moving threshold',flags,levels)
    # Feedback before any reset: baseline drive 1/4 and leak 1/2.
    for beta in [F(0),F(1,2),F(2,3),F(3,4),F(1),F(5,4)]:
        a=F(0);first=None;rho=(1+beta)/2
        for n in range(1,65):
            a=(a+F(1,4)+beta*a)/2
            assert a==(F(n,8) if rho==1 else F(1,8)*(1-rho**n)/(1-rho))
            if first is None and a>=H:first=n
        print('feedback',beta,'multiplier',rho,'first hit by 64',first)
    # Unroll all possible signed disturbances for a short magnitude history.
    for xs in product((0,1),repeat=6):
        a=trace(xs,'level')[1][-1]
        vals=[sum(F(s*x,2**(6-i)) for i,(s,x) in enumerate(zip(signs,xs))) for signs in product((-1,1),repeat=6)]
        assert min(vals)==-a and max(vals)==a
    print('All assertions passed.')
if __name__=='__main__':main()
