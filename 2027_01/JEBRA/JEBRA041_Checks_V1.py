"""JEBRA041. Python 3.10+ with assertions. No dependencies."""
from fractions import Fraction as F
from itertools import product
from collections import Counter,defaultdict
coeff=(-3,-2,-1,1,2,3)
steps=(F(1,2),F(1),F(2))
def response(s,k,t):return s*t+k*t**3
def choice(y,g):return 1 if g*y>=0 else -1
def evaluate():
    results=defaultdict(Counter)
    buckets=defaultdict(lambda:defaultdict(list))
    for s,k,t,g in product(coeff,coeff,steps,(-1,1)):
        y=response(s,k,t)
        a,b=response(s,k,1),response(s,k,2)
        ky=F(b-2*a,6)
        sy=a-ky
        assert (sy,ky)==(s,k)
        pred={'Slope':s*t,'Unit':a*t,'Cubic with slope':response(s,a-s,t),
              'Cubic with probes':response(sy,ky,t),'Direct':y}
        if y==0: results[t]['ties']+=1
        for name,v in pred.items():
            u=choice(v,g)
            gain=g*response(s,k,u*t)
            best=max(g*response(s,k,z*t) for z in (-1,1))
            results[t][name]+=gain<best
            assert best==abs(y)
        for name,v in [('Slope',s),('Unit',a),('Two probes',(a,b))]:
            buckets[name,t][g,v].append(g*y)
        # Known bound on |k|. Strict certificate.
        if abs(s)>3*t*t:
            assert choice(s*t,g)*g*y>0
            results[t]['certified']+=1
    for t in steps:
        print('step',t,dict(results[t]))
        for name in ['Slope','Unit','Two probes']:
            risk=sum(min(sum(v<0 for v in vals),sum(v>0 for v in vals))
                     for vals in buckets[name,t].values())
            print(name,'best wrong',risk)
            assert risk==results[t][name if name!='Two probes' else 'Cubic with probes']
    for name in ['Cubic with slope','Cubic with probes','Direct']:
        assert sum(row[name] for row in results.values())==0
    assert [results[t]['Slope'] for t in steps]==[0,12,36]
    assert [results[t]['Unit'] for t in steps]==[18,0,18]
    codes=set()
    for s,k in product(coeff,repeat=2):
        code=tuple(choice(response(s,k,t),1) for t in steps)
        if all(response(s,k,t) for t in steps):codes.add(code)
        for t,u in zip(steps,code):
            for goal in (-1,1):assert goal*response(s,k,goal*u*t)==abs(response(s,k,t))
    assert len(codes)==6
    assert all(tuple(choice(response(s,k,t),1) for t in steps) in codes for s,k in product(coeff,repeat=2))
    print('Strict action patterns',sorted(codes))
    # Model shift: same derivative and stored probes, opposite half-step actions.
    def altered(t):return t-2*t**3*(t*t-1)*(t*t-4)
    for t in (-2,-1,0,1,2):assert altered(t)==t
    assert altered(F(1,2))==F(-13,64)
    print("All checks passed.")
if __name__=='__main__':evaluate()
