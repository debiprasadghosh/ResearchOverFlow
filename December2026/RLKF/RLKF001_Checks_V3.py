"""Reproduce RLKF001 V3 examples with Python 3.10+ standard library. Run without -O."""
from math import exp, sqrt, log, pi, isclose
from statistics import NormalDist
from random import Random
from itertools import product
from functools import lru_cache
from fractions import Fraction as F

def check(a,b):
    assert isclose(a,b,abs_tol=1e-10),(a,b)

def plan(fee):
    # Unnormalised branch masses. Pay the fee only on reached nodes.
    @lru_cache(None)
    def risk(a,b,k):
        stop=min(a,b)
        if not k: return stop
        return min(stop,fee*(a+b)+risk(a/4,3*b/4,k-1)+risk(3*a/4,b/4,k-1))
    return [F(1,5)-risk(F(4,5),F(1,5),k) for k in range(3)]

def run():
    n=NormalDist()
    print('Grid 1% limit',1/sqrt(8*log(100)))
    check(2+(2-.8*2)**2/(2*(1-.8**2)),20/9)
    for c in (1,2):
        L=log(4/c)
        print('Gaussian cue',c,.2*c-.8*n.cdf(-L-.5)-.2*c*n.cdf(L-.5))
    for ca,cb,goal in [(1,1,0),(2,1,.10),(2,2,0),(4,1,.40),(12,1,0)]:
        check(min(.8*cb,.2*ca)-min(.2*cb,.15*ca)-min(.6*cb,.05*ca),goal)
    assert plan(F(1,25))==[0,0,F(17,2000)]
    assert plan(F(5,108))[-1]==0
    print('Two-look net gains',plan(F(1,25)))
    rng=Random(731)
    for _ in range(1000):
        v=[rng.uniform(-2,2) for i in range(4)]
        box=[sorted((rng.random(),rng.random())) for i in v]
        check(sum(min(x*l,x*u) for x,(l,u) in zip(v,box)),
              min(sum(x*y for x,y in zip(v,f)) for f in product(*box)))
    for _ in range(1000):
        # Predict Cov(position,heading) stepwise and from suffix displacements.
        path=[(rng.uniform(-2,2),rng.uniform(-2,2),rng.random()/100) for i in range(8)]
        x=y=cx=cy=q=0
        sources=[]
        for dx,dy,dq in path:
            sources.append((x,y,dq))
            q+=dq
            cx-=dy*q
            cy+=dx*q
            x+=dx
            y+=dy
        check(cx,-sum((y-b)*u for a,b,u in sources))
        check(cy,sum((x-a)*u for a,b,u in sources))
    for s in [-10,0,10]:
        C=.01*s
        S=1+.01*s*s
        tau=abs(C)/sqrt(S)
        print('Displacement, gain, continuous value',s,C/S,tau*tau)
        for m in (0,.05,.1):
            a=.05
            val=4*a*(tau*n.pdf(m/tau)-m*n.cdf(-m/tau)) if tau else 0
            # Independent midpoint integration of the change in optimal loss.
            h=.0002
            direct=sum(max(0,-4*a*(m+C/sqrt(S)*z))*n.pdf(z)*h
                       for z in ((i+.5)*h for i in range(-50000,50000)))
            assert abs(val-direct)<1e-10
            print('Margin, binary value',m,val)
    check(.1*(1-1.25/2)/(.01-.1**2/2),7.5)
    print('All checks passed.')
if __name__=='__main__': run()
