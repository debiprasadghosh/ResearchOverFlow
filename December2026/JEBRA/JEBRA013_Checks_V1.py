"""Exact arithmetic for JEBRA013. Python 3 standard library."""
from fractions import Fraction as F
from itertools import product
B=(0,1)
p=F(5,7)
def law(h):
    # Keys are the three observed votes and the orientation at the decision.
    out={}
    for s in product(B,repeat=4):
        prior=F(1,2)
        for i in range(3):
            prior*= h if s[i]!=s[i+1] else 1-h
        for x in product(B,repeat=3):
            mass=prior
            for i in range(3):
                mass*=p if x[i]==s[i] else 1-p
            k=(x,s[-1]);out[k]=out.get(k,0)+mass
    assert sum(out.values())==1
    return out
def best(h):
    dist=law(h)
    # All 16 binary summaries of the first two votes. Decoder sees summary and vote 3.
    def value(code):
        cells={}
        for (x,t),mass in dist.items():
            key=(code[2*x[0]+x[1]],x[2])
            cells.setdefault(key,[0,0])[t]+=mass
        return sum(max(m) for m in cells.values())
    def score(rule):
        return sum(m for (x,t),m in dist.items() if rule(x)==t)
    latest=score(lambda x:x[2])
    maj=score(lambda x:int(sum(x)>=2))
    binary=max(value(c) for c in product(B,repeat=4))
    full=value((0,1,2,3))
    assert latest<=binary<=full and maj<=full
    return latest,maj,binary,full
def platform(r):return F(66,100)+F(18,100)*r
if __name__=='__main__':
    assert F(9,10)*F(4,10)+F(1,10)*F(6,10)==F(42,100)
    assert (F(36,100)*F(4,5)+F(6,100)*F(1,5))/F(42,100)==p
    assert best(0)[-1]==F(275,343)
    for i in range(51):
        h=F(i,100)
        vals=best(h)
        if i in (0,5,10,15,20,25,50):
            print('hazard',h,'orientation',*[str(t) for t in vals])
            print('platform accuracy (%)',*[round(100*float(platform(t)),4) for t in vals])
        rho=1-2*h
        crit=rho*rho+F(40,49)*rho-1
        assert vals[3]==(vals[1] if crit>=0 else vals[0])
        assert vals[2]==(vals[0]+vals[3])/2
        assert vals[0]==F(1,2)+F(3,14)*rho
    print('51 hazards verified. Stable orientation gap:',best(0)[3]-best(0)[2])
    for votes, prior, buy in [((1,1,1),F(125,133),False),((1,0,1),F(5,7),True)]:
        dist=law(0)
        post=dist[votes,1]/(dist[votes,0]+dist[votes,1])
        assert post==prior
        prob=F(2,7)+F(3,7)*post
        assert (1-prob>F(35,100))==buy
        print(votes, 'confidence',float(prob),'check?',buy)
